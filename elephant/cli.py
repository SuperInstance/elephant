"""The ``elephant`` command: feel a room from any shell, in any language.

    elephant read chat.json            # or pipe: cat chat.txt | elephant read
    elephant compare standup.txt pub.txt
    elephant serve --port 4073         # HTTP on this machine
    elephant mcp                       # tools for an MCP client, over stdio
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional


def _load(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    from . import __version__

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve"]:
        from .roomd import main as serve
        # Ringing the fleet's inbox is something you ask for here, not a default.
        return serve(["--inbox", "", *argv[1:]])

    ap = argparse.ArgumentParser(prog="elephant", description="the temperature of a room")
    ap.add_argument("--version", action="version", version=f"elephant {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="feel one room (JSON, JSON Lines, or a transcript)")
    r.add_argument("file", nargs="?", default="-", help="a file, or - for standard input")
    r.add_argument("--name", help="what to call the room")
    r.add_argument("--say", action="store_true", help="print one sentence, not JSON")
    c = sub.add_parser("compare", help="walk from room B into room A")
    c.add_argument("a")
    c.add_argument("b")
    sub.add_parser("serve", help="HTTP on this machine (elephant serve --help)")
    sub.add_parser("mcp", help="MCP tools over stdio (needs the 'mcp' extra)")
    args = ap.parse_args(argv)

    if args.cmd == "mcp":
        try:
            from .mcp_server import build_server
        except ImportError:
            print("elephant: MCP needs the official SDK. Install the 'mcp' extra: "
                  "see docs/PLUG-IN.md", file=sys.stderr)
            return 2
        build_server().run("stdio")
        return 0

    from .connect import compare, read
    try:
        out = (read(_load(args.file), name=args.name) if args.cmd == "read"
               else compare(_load(args.a), _load(args.b)))
    except (OSError, TypeError, ValueError) as err:
        print(f"elephant: {err}", file=sys.stderr)
        return 2
    print(out["says"] if getattr(args, "say", False) else json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
