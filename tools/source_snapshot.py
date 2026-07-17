#!/usr/bin/env python3
"""Create and verify deterministic source snapshots for cross-host builds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import zipfile


EXCLUDED_DIRS = {
    ".cache", ".git", ".idea", ".trae", ".vscode", ".xmake",
    "__pycache__", "artifacts", "assets", "build", "dist", "refer",
}
EXCLUDED_FILES = {".DS_Store"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def included_files(root: Path) -> list[Path]:
    root = root.resolve()
    result = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.name in EXCLUDED_FILES or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError(f"source snapshot does not permit symlinks: {relative}")
        if path.is_file():
            result.append(path)
    return sorted(result, key=lambda value: value.relative_to(root).as_posix())


def build_manifest(root: Path) -> dict:
    root = root.resolve()
    files = []
    for path in included_files(root):
        relative = path.relative_to(root).as_posix()
        mode = stat.S_IMODE(path.stat().st_mode)
        files.append({
            "path": relative,
            "size": path.stat().st_size,
            "sha256": sha256(path),
            "executable": bool(mode & 0o111),
        })
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "snapshot_id": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }


def write_archive(root: Path, manifest: dict, output: Path) -> None:
    root = root.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in manifest["files"]:
            path = root / item["path"]
            info = zipfile.ZipInfo(item["path"], date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100755 if item["executable"] else 0o100644) << 16
            archive.writestr(info, path.read_bytes())


def verify(root: Path, expected: dict) -> dict:
    actual = build_manifest(root)
    expected_by_path = {item["path"]: item for item in expected["files"]}
    actual_by_path = {item["path"]: item for item in actual["files"]}
    paths = sorted(set(expected_by_path) | set(actual_by_path))
    rows = []
    for path in paths:
        wanted = expected_by_path.get(path)
        got = actual_by_path.get(path)
        rows.append({
            "path": path,
            "status": (
                "missing" if got is None else
                "extra" if wanted is None else
                "ok" if wanted == got else
                "mismatch"
            ),
        })
    return {
        "schema_version": 1,
        "expected_snapshot_id": expected["snapshot_id"],
        "actual_snapshot_id": actual["snapshot_id"],
        "passed": expected["snapshot_id"] == actual["snapshot_id"] and all(row["status"] == "ok" for row in rows),
        "files": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--root", type=Path, required=True)
    create.add_argument("--manifest", type=Path, required=True)
    create.add_argument("--archive", type=Path)

    check = subparsers.add_parser("verify")
    check.add_argument("--root", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "create":
        manifest = build_manifest(args.root)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if args.archive:
            write_archive(args.root, manifest, args.archive)
        print(json.dumps({
            "snapshot_id": manifest["snapshot_id"],
            "files": len(manifest["files"]),
            "manifest": str(args.manifest),
            "archive": str(args.archive) if args.archive else None,
            "archive_sha256": sha256(args.archive) if args.archive else None,
        }, indent=2))
        return 0

    expected = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = verify(args.root, expected)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
