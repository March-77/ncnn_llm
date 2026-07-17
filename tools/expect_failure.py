#!/usr/bin/env python3
"""Run a command and require a non-zero exit plus explicit diagnostics."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contains", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")

    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    sys.stdout.write(completed.stdout)
    if completed.returncode == 0:
        print("expected command failure, got exit code 0", file=sys.stderr)
        return 1
    missing = [needle for needle in args.contains if needle not in completed.stdout]
    if missing:
        print(f"missing expected diagnostics: {missing}", file=sys.stderr)
        return 1
    print(f"expected failure observed: exit_code={completed.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
