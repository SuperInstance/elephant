# Plug it in

The elephant can walk into any room that has words in it. You bring a
conversation in whatever shape you keep it; you get back one small JSON
reading. There are four ways in and they give the same answer.

| You have | Use | Needs |
|---|---|---|
| Python | `elephant.read(...)` | numpy |
| A shell, a cron job, any language | `elephant read` | the command on your `PATH` |
| Another service, a browser backend, a quilt sheet | `elephant serve`, then HTTP | nothing on your side |
| An AI client that speaks MCP | `elephant mcp` | the `mcp` extra |

## Install

Not on PyPI yet. **`pip install elephant` gets you a different project**, a
neuroscience library with the same import name. Until ours is published:

```bash
pip install "superinstance-elephant @ git+https://github.com/SuperInstance/elephant"
pip install "superinstance-elephant[mcp] @ git+https://github.com/SuperInstance/elephant"   # with MCP
```

The two projects cannot share one Python environment, because both install a
package called `elephant`. If you use the neuroscience one, give ours its own
environment (`pipx install git+https://github.com/SuperInstance/elephant`) and
talk to it by command, HTTP or MCP.

## Python

```python
import elephant

elephant.read("anna: this is great, thanks!\nben: cheers, love it")["warmth"]   # 0.1822
elephant.read(messages, name="lobby")
elephant.compare(standup, pub)["plunge"]    # + means the first room is warmer
```

`messages` can be any of these, mixed if you like:

| From | Looks like |
|---|---|
| a transcript | `"anna: hello\nben: hi"`, also `<anna> hello` and `[12:03] anna: hello` |
| a model API | `{"role": "user", "content": "..."}`, with `content` as text or parts |
| Slack | `{"user": "U1", "text": "...", "ts": "1700000000.000100", "reactions": [...]}` |
| Discord | `{"author": {"username": "anna"}, "content": "...", "timestamp": "2026-..."}` |
| Telegram | `{"from": {"first_name": "Anna"}, "text": "...", "date": 1700000000}` |
| your own | a pair `(author, text[, time])`, or a dict with `text`, `content`, `body` or `message` |

Wrap the list as `{"room": "lobby", "messages": [...]}` to name the room. Times
can be seconds, milliseconds or ISO 8601. These shapes follow each service's
usual message layout and are tested with small samples, not against live accounts.

For a room that keeps talking, feed any `Space` the same dicts and read when
you like:

```python
from elephant.space import ChatSpace

lobby = ChatSpace("lobby")
lobby.ingest(event)
elephant.read(lobby)
```

## Command

```bash
elephant read chat.json              # JSON, JSON Lines or a transcript
pbpaste | elephant read --say        # one sentence
elephant compare standup.txt pub.txt
```

Exit code 0 is a reading; 2 is input it could not read, explained on stderr.

## HTTP

```bash
elephant serve                       # 127.0.0.1:4073
curl --data-binary @chat.txt http://127.0.0.1:4073/read
```

| Call | Does |
|---|---|
| `POST /read` | reads the body and keeps nothing |
| `POST /compare` | `{"a": ..., "b": ...}` |
| `POST /ingest` | adds one message, `{"room": "lobby", ...}`, to a room it remembers |
| `GET /rooms/lobby/field` | that room now |
| `GET /field` | every room |

It listens on this machine only and has no login. Put your own door in front
before you share it. `examples/plug_in/client.mjs` is a JavaScript client.

## Quilt

An `api` cell is all it takes:

```yaml
- id: lobby
  kind: api
  endpoint: "http://127.0.0.1:4073/rooms/lobby/field"
- id: warm
  kind: formula
  expr: "lobby.warmth > 0"
```

The whole sheet is `examples/plug_in/quilt-sheet.yaml`, run against the
published `@superinstance/quilt-core` 0.3.3. To seal readings into the cell
ledger as well, see [quilt-bridge.md](quilt-bridge.md).

## MCP

```json
{ "mcpServers": { "elephant": { "command": "elephant", "args": ["mcp"] } } }
```

Two tools: `read_room` and `compare_rooms`. It uses the official Python SDK, and
was tried with that SDK's client in both its current and its older mode.

## The reading

```json
{"schema": "elephant.field/v1", "room": "pub", "warmth": 0.1822, "kappa": 2.2013,
 "dials": {"mood": 1.0, "panic": 0.0, "...": 0.0},
 "messages": 2, "skipped": 0, "timing": "assumed", "says": "☕ pub — easy conversation, ..."}
```

- `warmth` runs from about -1 to +1. `kappa` is how far the room sits from
  neutral. The [dials](../README.md#the-dials) each have their own range.
- An empty room has no temperature: `warmth` and `kappa` are `null`.
- `timing` is `given`, `assumed` (no times, so one message a minute was
  supposed) or `mixed`. `volume` and `presence` lean on time; trust them less
  when it is not `given`.
- `skipped` counts entries with no words, and system prompts.
- The words themselves are not in the reading. The room's name is.
- New fields may appear in `v1`. Existing ones keep their meaning.

`GET /rooms/.../field` is the daemon's older shape: `warmth`, `kappa`, `dials`,
`messages` and `ts`, without `schema`.

## Before you act on a reading

The dials count **English keywords**. They miss sarcasm, context and most other
languages. This is a real reading:

> *the deploy failed again, everything is broken* / *I am sorry. Let me look at
> the logs.* / *thank you, that is kind* → "easy conversation, steady and
> comfortable", warmth +0.20

So use it as a hint, compare a room with itself over time, and do not use it to
score, rank or discipline people. If you need better ears, pass your own:

```python
from elephant.dial import Dial, DialBank

class Lunch(Dial):
    name = "lunch"
    def read(self, room):
        return float(any("lunch" in m.words for m in room.messages))

elephant.read(messages, bank=DialBank([Lunch()]))["dials"]    # {"lunch": 1.0}
```
