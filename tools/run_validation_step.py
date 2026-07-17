#!/usr/bin/env python3
"""Run one validation command and preserve a machine-readable receipt."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys


SENSITIVE_MARKERS = ("PASSWORD", "PASSWD", "TOKEN", "SECRET", "API_KEY", "PRIVATE_KEY")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path: Path) -> dict:
    path = path.resolve()
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_file():
        return {
            "path": str(path),
            "exists": True,
            "type": "file",
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
    return {"path": str(path), "exists": True, "type": "directory"}


def parse_env(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"environment override must be NAME=VALUE: {value}")
        name, content = value.split("=", 1)
        if not name or any(marker in name.upper() for marker in SENSITIVE_MARKERS):
            raise ValueError(f"refusing to record a potentially sensitive environment name: {name}")
        result[name] = content
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a command is required after --")

    try:
        overrides = parse_env(args.env)
    except ValueError as exc:
        parser.error(str(exc))

    cwd = args.cwd.resolve()
    log_path = args.log if args.log.is_absolute() else cwd / args.log
    receipt_path = args.receipt if args.receipt.is_absolute() else cwd / args.receipt
    log_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(overrides)
    started = utc_now()

    interrupted = False
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            exit_code = process.wait()
        except KeyboardInterrupt:
            interrupted = True
            process.send_signal(signal.SIGINT)
            exit_code = process.wait()
            if exit_code == 0:
                exit_code = 130

    receipt = {
        "schema_version": 1,
        "command": command,
        "cwd": str(cwd),
        "environment_overrides": overrides,
        "platform": platform.platform(),
        "python": sys.version,
        "started_at": started,
        "finished_at": utc_now(),
        "exit_code": exit_code,
        "interrupted": interrupted,
        "inputs": [describe(path if path.is_absolute() else cwd / path) for path in args.input],
        "outputs": [describe(path if path.is_absolute() else cwd / path) for path in args.output],
        "log": describe(log_path),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
