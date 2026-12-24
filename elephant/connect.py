"""Two functions the rest of the world can hold: ``read`` and ``compare``.

    >>> import elephant
    >>> elephant.read("anna: this is great, thanks!\\nben: cheers :)")["warmth"]

Both take a conversation in any shape :mod:`elephant.messages` knows and give
back plain JSON-ready dicts, so the same answer comes out of Python, the
``elephant`` command, ``roomd``'s HTTP and MCP. The reading holds numbers and
the room's name, and none of the words that were said.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .dial import DialBank
from .dials import DEFAULT_DIALS
from .field import RoomField, read_field
from .messages import to_messages
from .room import Room
from .space import Space, _chat_tint

READING = "elephant.field/v1"
CONTRAST = "elephant.contrast/v1"


def read(source: Any, name: Optional[str] = None,
         bank: Optional[DialBank] = None) -> Dict[str, Any]:
    """Feel one room. An empty room has no temperature: its numbers are None."""
    return _read(source, name, bank)[0]


def compare(a: Any, b: Any, bank: Optional[DialBank] = None) -> Dict[str, Any]:
    """Walk from room `b` into room `a`.

    ``gap`` is how different the two rooms are; ``plunge`` is how much warmer
    (+) or colder (-) `a` feels than `b`. Both are None if either is empty.
    """
    ra, fa = _read(a, None, bank)
    rb, fb = _read(b, None, bank)
    both = fa is not None and fb is not None
    return {
        "schema": CONTRAST,
        "a": ra,
        "b": rb,
        "gap": round(fa.distance(fb), 4) if both else None,
        "plunge": round(fa.sauna_plunge_gap(fb), 4) if both else None,
    }


def _read(source: Any, name: Optional[str],
          bank: Optional[DialBank]) -> Tuple[Dict[str, Any], Optional[RoomField]]:
    space = source if isinstance(source, Space) else None
    heard = to_messages(space.room if space else source)
    label = name or (space.name if space else heard.name) or "room"
    out: Dict[str, Any] = {
        "schema": READING, "room": label, "warmth": None, "kappa": None,
        "dials": {}, "messages": len(heard.messages), "skipped": heard.skipped,
        "timing": heard.timing, "says": f"{label} is empty",
    }
    if not heard.messages:
        return out, None
    field = (space.read(bank) if space
             else read_field(Room(label, heard.messages), bank or DialBank(DEFAULT_DIALS)))
    dials = dict(field.readings)
    if bank is None:
        dials.pop("vision", None)   # words alone give the eye nothing to go on
    out.update(
        warmth=round(field.warmth(), 4),
        kappa=round(field.concentration(), 4),
        dials={k: round(float(v), 4) for k, v in dials.items()},
        says=_chat_tint(label, field, len(heard.messages)),
    )
    return out, field
