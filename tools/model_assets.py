#!/usr/bin/env python3
"""Download, verify, and reproducibly package external ncnn model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdefABCDEF" for character in value
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("files"), list):
        raise ValueError("asset manifest must use schema_version 1 and contain files[]")
    seen: set[str] = set()
    for index, item in enumerate(data["files"]):
        if not isinstance(item, dict):
            raise ValueError(f"asset manifest files[{index}] must be an object")
        relative = item.get("path")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"asset manifest files[{index}].path must be a non-empty string")
        if relative in seen:
            raise ValueError(f"duplicate asset path: {relative}")
        seen.add(relative)
        if not _is_sha256(item.get("sha256")):
            raise ValueError(f"asset manifest has invalid SHA-256 for {relative}")
        size = item.get("size")
        if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise ValueError(f"asset manifest has invalid size for {relative}")
    return data


def safe_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"asset path escapes root: {relative}")
    return target


def has_symlink_component(root: Path, relative: str) -> bool:
    current = root.resolve()
    for component in Path(relative).parts:
        current = current / component
        if current.is_symlink():
            return True
    return False


def verify(manifest: dict, root: Path) -> list[dict]:
    results = []
    for item in manifest["files"]:
        target = safe_path(root, item["path"])
        symlink = has_symlink_component(root, item["path"])
        exists = target.is_file()
        size = target.stat().st_size if exists else None
        digest = sha256(target) if exists else None
        expected_hash = item["sha256"].lower()
        expected_size = item.get("size")
        ok = exists and not symlink and digest == expected_hash and (
            expected_size is None or size == expected_size
        )
        results.append({
            "path": item["path"], "exists": exists, "size": size,
            "sha256": digest, "symlink": symlink, "ok": ok,
        })
    return results


def snapshot(root: Path, *, exclude: set[str] | None = None) -> list[dict]:
    excluded = exclude or set()
    files = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing to snapshot symlink: {relative}")
        files.append({
            "path": relative,
            "size": path.stat().st_size,
            "sha256": sha256(path),
        })
    return files


def download(manifest: dict, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for item in manifest["files"]:
        target = safe_path(root, item["path"])
        if target.is_file() and sha256(target) == item["sha256"].lower():
            print(f"verified {item['path']}")
            continue
        urls = item.get("urls", [])
        if not urls:
            raise RuntimeError(f"no download URL for {item['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        error = None
        for url in urls:
            try:
                with tempfile.NamedTemporaryFile(delete=False, dir=target.parent) as tmp:
                    temporary = Path(tmp.name)
                try:
                    print(f"downloading {item['path']} from {url}")
                    urllib.request.urlretrieve(url, temporary)
                    if sha256(temporary) != item["sha256"].lower():
                        raise RuntimeError("SHA-256 mismatch")
                    if item.get("size") is not None and temporary.stat().st_size != item["size"]:
                        raise RuntimeError("size mismatch")
                    os.replace(temporary, target)
                    error = None
                    break
                finally:
                    temporary.unlink(missing_ok=True)
            except Exception as exc:  # try mirrors in declared order
                error = exc
        if error is not None:
            raise RuntimeError(f"failed to download {item['path']}: {error}")


def package(manifest: dict, root: Path, output: Path) -> None:
    failures = [row for row in verify(manifest, root) if not row["ok"]]
    if failures:
        raise RuntimeError(f"refusing to package unverified assets: {failures}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(manifest["files"], key=lambda value: value["path"]):
            source = safe_path(root, item["path"])
            info = zipfile.ZipInfo(item["path"], date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, source.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "verify", "package"):
        command = subparsers.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--root", type=Path, required=True)
        if name == "package":
            command.add_argument("--output", type=Path, required=True)
    create = subparsers.add_parser("snapshot")
    create.add_argument("--root", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--model", required=True)
    create.add_argument("--source", required=True)
    create.add_argument("--exclude", action="append", default=["conversion.json"])
    args = parser.parse_args()
    if args.command == "snapshot":
        manifest = {
            "schema_version": 1,
            "model": args.model,
            "source": args.source,
            "files": snapshot(args.root, exclude=set(args.exclude)),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "manifest": str(args.output),
            "files": len(manifest["files"]),
            "sha256": sha256(args.output),
        }, indent=2, ensure_ascii=False))
        return 0
    manifest = load_manifest(args.manifest)
    if args.command == "download":
        download(manifest, args.root)
    elif args.command == "verify":
        results = verify(manifest, args.root)
        print(json.dumps({"files": results}, indent=2, ensure_ascii=False))
        return 0 if all(row["ok"] for row in results) else 1
    else:
        package(manifest, args.root, args.output)
        print(json.dumps({"package": str(args.output), "sha256": sha256(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
