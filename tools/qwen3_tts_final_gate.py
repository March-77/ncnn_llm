#!/usr/bin/env python3
"""Aggregate immutable Qwen3-TTS completion evidence into PASS.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlparse


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def valid_public_url(value: str, *, kind: str) -> bool:
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.netloc != "github.com":
        return False
    lowered = value.lower()
    if any(token in lowered for token in ("placeholder", "example.com", "todo")):
        return False
    if kind == "discussion":
        return "/discussions/" in parsed.path
    return len([part for part in parsed.path.split("/") if part]) >= 2


def evaluate(
    *,
    receipts: list[Path],
    reports: list[Path],
    statuses: list[Path],
    ctest_logs: list[Path],
    dependency_logs: list[Path],
    source_manifest: Path,
    repo_url: str,
    discussion_url: str,
    commit: str,
) -> dict:
    checks: list[dict] = []

    def record(name: str, passed: bool, detail: object) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    inputs: list[dict] = []
    for path in receipts:
        data = load_json(path)
        passed = data.get("exit_code") == 0 and not data.get("interrupted", False)
        record(f"receipt:{path.name}", passed, {"exit_code": data.get("exit_code")})
        inputs.append({"path": str(path), "sha256": sha256(path)})

    for path in reports:
        data = load_json(path)
        record(f"report:{path.name}", data.get("passed") is True, {"passed": data.get("passed")})
        inputs.append({"path": str(path), "sha256": sha256(path)})

    for path in statuses:
        data = load_json(path)
        passed = data.get("exit_code") == 0 and data.get("swap_cleanup_ok", True) is True
        record(
            f"status:{path.name}",
            passed,
            {"exit_code": data.get("exit_code"), "swap_cleanup_ok": data.get("swap_cleanup_ok")},
        )
        inputs.append({"path": str(path), "sha256": sha256(path)})

    for path in ctest_logs:
        text = path.read_text(encoding="utf-8", errors="replace")
        passed = "100% tests passed, 0 tests failed out of 12" in text
        record(f"ctest:{path.name}", passed, "12/12" if passed else "missing 12/12 marker")
        inputs.append({"path": str(path), "sha256": sha256(path)})

    forbidden = ("not found", "libpython", "libtorch", "onnxruntime", "libpnnx")
    for path in dependency_logs:
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        hits = [token for token in forbidden if token in text]
        record(f"dependencies:{path.name}", not hits, {"forbidden_hits": hits})
        inputs.append({"path": str(path), "sha256": sha256(path)})

    source = load_json(source_manifest)
    snapshot_id = source.get("snapshot_id")
    record(
        "source_snapshot",
        isinstance(snapshot_id, str) and bool(re.fullmatch(r"[0-9a-f]{64}", snapshot_id)),
        snapshot_id,
    )
    inputs.append({"path": str(source_manifest), "sha256": sha256(source_manifest)})

    record("repository_url", valid_public_url(repo_url, kind="repository"), repo_url)
    record("discussion_url", valid_public_url(discussion_url, kind="discussion"), discussion_url)
    record("commit", bool(re.fullmatch(r"[0-9a-f]{40}", commit)), commit)

    passed = all(item["passed"] for item in checks)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "scope": "Qwen3-TTS 0.6B CustomVoice offline batch-1 greedy CPU FP32",
        "source_snapshot_id": snapshot_id,
        "repository_url": repo_url,
        "discussion_url": discussion_url,
        "commit": commit,
        "checks": checks,
        "inputs": inputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--status", type=Path, action="append", default=[])
    parser.add_argument("--ctest-log", type=Path, action="append", default=[])
    parser.add_argument("--dependency-log", type=Path, action="append", default=[])
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--repo-url", required=True)
    parser.add_argument("--discussion-url", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = evaluate(
        receipts=args.receipt,
        reports=args.report,
        statuses=args.status,
        ctest_logs=args.ctest_log,
        dependency_logs=args.dependency_log,
        source_manifest=args.source_manifest,
        repo_url=args.repo_url,
        discussion_url=args.discussion_url,
        commit=args.commit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
