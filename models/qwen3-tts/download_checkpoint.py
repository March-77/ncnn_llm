#!/usr/bin/env python3
"""Download and verify the pinned official Qwen3-TTS checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path) -> dict:
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if (
        checkpoint.get("schema_version") != 1
        or not checkpoint.get("model_id")
        or not checkpoint.get("revision")
        or checkpoint["revision"] in {"main", "master"}
        or not isinstance(checkpoint.get("files"), list)
    ):
        raise ValueError("invalid or unpinned checkpoint manifest")
    return checkpoint


def safe_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"checkpoint path escapes root: {relative}")
    return target


def verify(checkpoint: dict, root: Path) -> list[dict]:
    rows = []
    for item in checkpoint["files"]:
        target = safe_path(root, item["path"])
        exists = target.is_file()
        size = target.stat().st_size if exists else None
        digest = sha256(target) if exists else None
        rows.append(
            {
                "path": item["path"],
                "exists": exists,
                "size": size,
                "sha256": digest,
                "ok": (
                    exists
                    and size == item["size"]
                    and digest == item["sha256"].lower()
                ),
            }
        )
    return rows


def download(checkpoint: dict, root: Path, max_workers: int) -> None:
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=checkpoint["model_id"],
        revision=checkpoint["revision"],
        local_dir=root,
        allow_patterns=[item["path"] for item in checkpoint["files"]],
        max_workers=max_workers,
    )
    failures = [row for row in verify(checkpoint, root) if not row["ok"]]
    if failures:
        raise RuntimeError(f"checkpoint verification failed: {failures}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("download", "verify"),
        help="download also performs a full size and SHA-256 verification",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.manifest)
    if args.command == "download":
        download(checkpoint, args.root, args.max_workers)
    rows = verify(checkpoint, args.root)
    report = {
        "model_id": checkpoint["model_id"],
        "revision": checkpoint["revision"],
        "files": rows,
        "passed": all(row["ok"] for row in rows),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
