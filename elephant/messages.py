"""The door: whatever a chat looks like where it lives, make it Messages.

Every space keeps its talk in its own shape: ``role``/``content`` from a model
API, ``user``/``text``/``ts`` from Slack, ``author``/``content``/``timestamp``
from Discord, ``from``/``text``/``date`` from Telegram, or a pasted transcript.
Nobody should have to rewrite theirs before the elephant can feel the room, so
the shapes are met here, once, and everything else (``read``, the ``Space``
adapters, ``roomd``, the command line, MCP) comes in through this door.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from .room import Message, Room

STEP = 60.0  # seconds assumed between messages that carry no time

TEXT_KEYS = ("text", "content", "body", "message")
AUTHOR_KEYS = ("author", "user", "username", "name", "from", "sender", "speaker", "role")
NAME_KEYS = ("display_name", "global_name", "username", "name", "first_name", "login", "id")
TIME_KEYS = ("ts", "timestamp", "created_at", "date", "time")
ROOM_KEYS = ("room", "name", "channel")
# Instructions to a model are not something anyone said in the room.
SILENT_ROLES = {"system", "developer"}

_SPEAKER = re.compile(
    r"^(?:\[[^\]]*\]\s*|\d{1,2}:\d{2}(?::\d{2})?\s+)?"     # an optional clock
    r"(?:<([^<>]{1,40})>|([^\s:<>][^:<>]{0,39}):)\s+(\S.*)$")


class Heard(NamedTuple):
    """What came through the door."""
    messages: List[Message]
    name: Optional[str]     # the room's name, if the source carried one
    timing: str             # "given", "assumed", "mixed", or "none"
    skipped: int            # entries with no words: images, tool calls, system prompts


def to_message(event: Any, ts: float = 0.0, author: str = "[room]") -> Message:
    """One native event as a Message; `ts` and `author` fill what it lacks."""
    return _message(event, ts, author)[0]


def to_messages(source: Any) -> Heard:
    """A whole conversation, in any of the shapes above, oldest first."""
    name: Optional[str] = None
    if isinstance(source, (str, bytes)):
        source = parse_text(source.decode("utf-8") if isinstance(source, bytes) else source)
    if isinstance(source, Room):
        return Heard(list(source.messages), source.name,
                     "given" if source.messages else "none", 0)
    if isinstance(source, Mapping):
        if isinstance(source.get("messages"), (list, tuple)):
            name = next((str(source[k]) for k in ROOM_KEYS
                         if isinstance(source.get(k), (str, int))), None)
            source = source["messages"]
        else:
            source = [source]
    elif isinstance(source, Message):
        source = [source]
    if not isinstance(source, Iterable):
        raise TypeError(f"cannot read a room from {type(source).__name__!r}")

    out: List[Message] = []
    timed = skipped = 0
    clock = 0.0
    for event in source:
        if isinstance(event, Mapping) and str(event.get("role", "")).lower() in SILENT_ROLES:
            skipped += 1
            continue
        msg, had_time = _message(event, clock, "[room]")
        if not msg.text.strip():
            skipped += 1
            continue
        clock = msg.ts + STEP
        timed += had_time
        out.append(msg)
    timing = ("none" if not out else "given" if timed == len(out)
              else "assumed" if not timed else "mixed")
    out.sort(key=lambda m: m.ts)
    return Heard(out, name, timing, skipped)


def parse_text(text: str) -> Any:
    """JSON, JSON Lines, or a pasted transcript (``anna: hello`` per line)."""
    text = text.strip()
    if text[:1] in ("{", "["):
        try:
            return json.loads(text)
        except ValueError:
            pass
        try:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError:
            pass  # a transcript may well begin with "[12:03]"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    spoken = [_SPEAKER.match(line) for line in lines]
    if sum(m is not None for m in spoken) * 2 < len(lines) or not lines:
        return lines        # prose: each line is something the room said
    out: List[Tuple[str, str]] = []
    for line, m in zip(lines, spoken):
        if m:
            out.append((m.group(1) or m.group(2), m.group(3)))
        elif out:           # a wrapped line belongs to whoever was speaking
            out[-1] = (out[-1][0], f"{out[-1][1]} {line}")
        else:
            out.append(("[room]", line))
    return out


# ---------------------------------------------------------------------- #
def _message(event: Any, ts: float, author: str) -> Tuple[Message, bool]:
    if isinstance(event, Message):
        return event, True
    if isinstance(event, str):
        return Message(author=author, text=event, ts=ts), False
    if isinstance(event, (tuple, list)) and len(event) >= 2:
        given = len(event) > 2 and event[2] is not None
        return Message(author=str(event[0]), text=str(event[1]),
                       ts=_seconds(event[2]) if given else ts), given
    if isinstance(event, Mapping):
        present = [k for k in TEXT_KEYS if k in event]
        if not present:
            raise TypeError(
                f"cannot coerce this message: none of {', '.join(TEXT_KEYS)} "
                f"among its keys ({', '.join(map(str, list(event)[:8]))})")
        text = next((t for t in (_words(event[k]) for k in present) if t), "")
        when = next((event[k] for k in TIME_KEYS if event.get(k) is not None), None)
        who = next((n for n in (_who(event.get(k)) for k in AUTHOR_KEYS) if n), author)
        at = ts if when is None else _seconds(when)
        return Message(author=who, text=text, ts=at,
                       reactions=_reactions(event.get("reactions")),
                       replies=[_message(r, at, author)[0]
                                for r in event.get("replies") or []
                                if isinstance(r, (Message, str, tuple, list, Mapping))
                                and _has_text(r)]), when is not None
    raise TypeError(
        f"cannot coerce {type(event).__name__!r} to a Message "
        f"(want Message, str, (author, text[, ts]), or a dict with "
        f"{'/'.join(TEXT_KEYS)})")


def _has_text(event: Any) -> bool:
    # Slack's `replies` are pointers (user + ts), with nothing in them to read.
    return not isinstance(event, Mapping) or any(k in event for k in TEXT_KEYS)


def _words(value: Any) -> str:
    """Text, or the text parts of a multi-part message."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return _words(value.get("text"))
    if isinstance(value, (list, tuple)):
        return " ".join(p for p in map(_words, value) if p)
    return ""


def _who(value: Any) -> str:
    if isinstance(value, Mapping):
        return next((str(value[k]) for k in NAME_KEYS if value.get(k)), "")
    return "" if value is None or isinstance(value, (list, tuple)) else str(value)


def _seconds(value: Any) -> float:
    """Seconds from a number, a numeric string, or an ISO 8601 time."""
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            n = float(value)
        except (TypeError, ValueError):
            try:
                moment = datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", str(value)))
            except ValueError:
                raise ValueError(f"cannot read a time from {value!r}") from None
        else:
            if n != n or n in (float("inf"), float("-inf")):
                raise ValueError(f"cannot read a time from {value!r}")
            return n / 1000.0 if abs(n) > 1e11 else n   # JavaScript counts milliseconds
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _reactions(value: Any) -> Dict[str, int]:
    if isinstance(value, Mapping):
        return {str(k): int(v) for k, v in value.items() if isinstance(v, (int, float))}
    out: Dict[str, int] = {}
    for r in value if isinstance(value, (list, tuple)) else []:
        if isinstance(r, Mapping):
            key = _who(r.get("emoji")) or _who(r.get("name")) or "reaction"
            count = r.get("count", 1)
            out[key] = out.get(key, 0) + (int(count) if isinstance(count, (int, float)) else 1)
        else:
            out[str(r)] = out.get(str(r), 0) + 1
    return out
