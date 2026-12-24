"""The front door: any chat in, one JSON shape out, the same by every route."""
import json
import pathlib
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import elephant
from elephant import roomd
from elephant.messages import to_message, to_messages
from elephant.space import ChatSpace, SensorSpace

LINES = [("anna", "this is great, thanks everyone!"), ("ben", "cheers, love it")]
WARM = "\n".join(f"{who}: {text}" for who, text in LINES)
COLD = "skipper: alarm, we have a breach\ndeckhand: panic! fire! run!"
T0 = 1_700_000_000

SHAPES = {
    "pairs": LINES,
    "transcript": WARM,
    "model api": [{"role": w, "content": t} for w, t in LINES],
    "model api, parts": [{"role": w, "content": [{"type": "text", "text": t}]} for w, t in LINES],
    "slack": {"messages": [{"user": w, "text": t, "ts": f"{T0 + 60 * i}.000100"}
                           for i, (w, t) in enumerate(LINES)][::-1]},   # newest first
    "discord": [{"author": {"id": "1", "username": w}, "content": t,
                 "timestamp": f"2023-11-14T22:1{i}:00.000000+00:00"}
                for i, (w, t) in enumerate(LINES)],
    "telegram": [{"from": {"first_name": w}, "text": t, "date": T0 + 60 * i}
                 for i, (w, t) in enumerate(LINES)],
    "javascript clock": [{"author": w, "text": t, "ts": (T0 + 60 * i) * 1000}
                         for i, (w, t) in enumerate(LINES)],
}


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_reads_the_same(shape):
    heard = to_messages(SHAPES[shape])
    assert [(m.author, m.text) for m in heard.messages] == LINES
    assert heard.messages[1].ts - heard.messages[0].ts == pytest.approx(60, abs=0.01)
    assert elephant.read(SHAPES[shape])["dials"] == elephant.read(LINES)["dials"]


def test_the_contract():
    r = elephant.read(WARM, name="pub")
    assert set(r) == {"schema", "room", "warmth", "kappa", "dials", "messages",
                      "skipped", "timing", "says"}
    assert (r["schema"], r["room"], r["timing"]) == ("elephant.field/v1", "pub", "assumed")
    assert "vision" not in r["dials"]            # nobody was looking
    assert json.loads(json.dumps(r)) == r
    assert "great" not in json.dumps(r)          # the words stay in the room


def test_same_numbers_as_the_long_way_round():
    room = ChatSpace("x").ingest(*LINES)
    assert elephant.read(LINES)["warmth"] == round(room.read().warmth(), 4)
    assert elephant.read(room)["warmth"] == elephant.read(room.room)["warmth"]
    assert elephant.read(SensorSpace("deck"))["messages"] == 0


def test_an_empty_room_has_no_temperature():
    for nothing in ("", [], {"messages": []}, [{"role": "assistant", "content": None}]):
        r = elephant.read(nothing)
        assert r["warmth"] is None and r["dials"] == {} and r["timing"] == "none"
    assert elephant.compare("", WARM)["gap"] is None


def test_compare_is_signed():
    c = elephant.compare(WARM, COLD)
    assert c["plunge"] > 0 and c["gap"] > 0
    assert elephant.compare(COLD, WARM)["plunge"] == -c["plunge"]


def test_system_prompts_are_not_talk():
    heard = to_messages([{"role": "system", "content": "PANIC! FIRE!"},
                         {"role": "user", "content": "hello"}])
    assert (len(heard.messages), heard.skipped) == (1, 1)


def test_times_are_reported_honestly():
    assert to_messages([{"text": "a", "ts": 5}, {"text": "b", "ts": 9}]).timing == "given"
    assert to_messages([{"text": "a", "ts": 5}, "b"]).timing == "mixed"
    with pytest.raises(ValueError, match="time"):
        elephant.read([{"text": "a", "ts": "yesterday-ish"}])
    with pytest.raises(ValueError, match="time"):
        elephant.read([{"text": "a", "ts": "nan"}])


def test_reactions_and_replies():
    slack = to_message({"user": "a", "text": "hi", "ts": "1.0",
                        "reactions": [{"name": "tada", "count": 3, "users": ["b"]}],
                        "replies": [{"user": "b", "ts": "2.0"}]})   # pointers, no words
    assert slack.reactions == {"tada": 3} and slack.replies == []
    discord = to_message({"content": "hi", "reactions": [{"emoji": {"name": "🎉"}, "count": 2}],
                          "replies": [{"content": "ha", "author": {"username": "b"}}]})
    assert discord.reactions == {"🎉": 2} and discord.replies[0].author == "b"


def test_transcripts_wrap_and_prose_is_the_room():
    heard = to_messages("[12:03] anna: hello\nand welcome\n<ben> hi")
    assert [(m.author, m.text) for m in heard.messages] == [
        ("anna", "hello and welcome"), ("ben", "hi")]
    assert to_messages("A quiet bar.\nRain on the glass.").messages[0].author == "[room]"


def test_a_message_with_no_words_says_which_keys_it_wanted():
    with pytest.raises(TypeError, match="text, content"):
        elephant.read([{"user": "a", "note": "hi"}])
    with pytest.raises(TypeError):
        elephant.read(42)


def test_every_space_takes_native_dicts():
    space = ChatSpace("general").ingest(*SHAPES["discord"])
    assert space.room.messages[0].author == "anna"


# -- the command ------------------------------------------------------- #
def run(*argv, text=""):
    return subprocess.run([sys.executable, "-m", "elephant", *argv], input=text,
                          capture_output=True, text=True, encoding="utf-8")


def test_command(tmp_path):
    out = run("read", "--name", "pub", text=WARM)
    assert json.loads(out.stdout) == elephant.read(WARM, name="pub")
    jsonl = "\n".join(json.dumps({"user": w, "text": t}) for w, t in LINES)
    assert json.loads(run("read", text=jsonl).stdout)["messages"] == 2
    assert run("read", "--say", text=WARM).stdout.startswith(("☕", "✨"))
    (tmp_path / "a").write_text(WARM)
    (tmp_path / "b").write_text(COLD)
    out = run("compare", str(tmp_path / "a"), str(tmp_path / "b"))
    assert json.loads(out.stdout) == elephant.compare(WARM, COLD)
    bad = run("read", text='[{"nope": 1}]')
    assert bad.returncode == 2 and "Traceback" not in bad.stderr


# -- HTTP -------------------------------------------------------------- #
@pytest.fixture
def url(monkeypatch):
    daemon = roomd.RoomDaemon()
    monkeypatch.setattr(roomd._Handler, "daemon_ref", daemon)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), roomd._Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def post(url, body, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, data=data, headers=headers or {})) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_http(url):
    assert post(f"{url}/read", {"room": "pub", "messages": SHAPES["discord"]}) == (
        200, elephant.read(SHAPES["discord"], name="pub"))
    assert post(f"{url}/read", WARM.encode())[1] == elephant.read(WARM)
    assert post(f"{url}/compare", {"a": WARM, "b": COLD})[1] == elephant.compare(WARM, COLD)
    assert roomd._Handler.daemon_ref.rooms == {}          # /read keeps nothing
    assert post(f"{url}/compare", {"a": WARM})[0] == 400
    assert post(f"{url}/read", {"nope": 1})[0] == 400
    assert post(f"{url}/read", b"", {"Content-Length": str(roomd.MAX_BODY + 1)})[0] == 413


def test_ingest_takes_native_messages(url):
    for m in SHAPES["discord"]:
        assert post(f"{url}/ingest", {"room": "general", **m})[0] == 200
    with urllib.request.urlopen(f"{url}/rooms/general/field") as r:
        assert json.load(r)["warmth"] == elephant.read(SHAPES["discord"])["warmth"]


def test_one_bad_event_does_not_stop_the_file(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_text('{"text": "a", "ts": "never"}\nnot json\n[1]\n{"text": "hello"}\n')
    daemon = roomd.RoomDaemon()
    assert daemon.ingest_file(str(log)) == 1
    assert daemon.rooms["default"].messages[0].text == "hello"


# -- MCP, through the official client ---------------------------------- #
def test_mcp():
    pytest.importorskip("mcp")
    import asyncio
    from mcp import Client, StdioServerParameters

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "elephant", "mcp"],
                                       cwd=str(pathlib.Path(__file__).parent.parent))
        async with Client(params) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            one = await client.call_tool("read_room", {"conversation": WARM, "name": "pub"})
            two = await client.call_tool("compare_rooms", {"a": SHAPES["model api"], "b": COLD})
            return tools, one.structured_content, two.structured_content

    tools, one, two = asyncio.run(go())
    assert tools == {"read_room", "compare_rooms"}
    assert one == elephant.read(WARM, name="pub")
    assert two["plunge"] == elephant.compare(WARM, COLD)["plunge"]


def test_the_documented_examples_hold():
    assert elephant.read("anna: this is great, thanks!\nben: cheers, love it")["warmth"] == 0.1822
    support = [{"role": "user", "content": "the deploy failed again, everything is broken"},
               {"role": "assistant", "content": "I am sorry. Let me look at the logs."},
               {"role": "user", "content": "thank you, that is kind"}]
    r = elephant.read(support)
    assert "easy conversation" in r["says"] and round(r["warmth"], 2) == 0.20
