"""Replay synthetic or recorded snapshots only. Never opens device interfaces."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .gate import CommandGate, Decision, Interlocks, Limits, Snapshot


def apply_event(gate: CommandGate, event: dict) -> Decision:
    kind = event["event"]
    if kind == "disarm":
        return gate.disarm()
    if kind == "reset":
        return gate.reset(manual_ack=event["manual_ack"], drive_disabled=event["drive_disabled"])
    if kind not in ("arm", "tick"):
        raise ValueError("unrecognized event")
    sample = Snapshot(**event["sample"])
    interlocks = Interlocks(**event["interlocks"])
    if kind == "arm":
        return gate.arm(event["now_s"], sample, interlocks, manual_request=event["manual_request"])
    return gate.tick(event["now_s"], sample, interlocks, event["requested_action"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limits", type=Path, help="Explicit limits JSON object")
    parser.add_argument("events", help="JSON lines of arm/tick/reset/disarm events, or - for stdin")
    args = parser.parse_args(argv)
    try:
        gate = CommandGate(Limits(**json.loads(args.limits.read_text(encoding="utf-8"))))
        stream = nullcontext(sys.stdin) if args.events == "-" else Path(args.events).open(encoding="utf-8")
        with stream as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    decision = apply_event(gate, json.loads(line))
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    print(json.dumps({
                        "line": line_number, "state": "faulted", "drive_enable": False,
                        "action": 0.0, "reason": "malformed_replay_event",
                    }), flush=True)
                    print(f"replay stopped at line {line_number}: {error}", file=sys.stderr)
                    return 2
                print(json.dumps({"line": line_number, **asdict(decision)}), flush=True)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        print(f"replay not run: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
