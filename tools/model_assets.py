#!/usr/bin/env python3
"""Download, verify, and reproducibly package external ncnn model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("files"), list):
        raise ValueError("asset manifest must use schema_version 1 and contain files[]")
    return data


def safe_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"asset path escapes root: {relative}")
    return target


def verify(manifest: dict, root: Path) -> list[dict]:
    results = []
    for item in manifest["files"]:
        target = safe_path(root, item["path"])
        exists = target.is_file()
        size = target.stat().st_size if exists else None
        digest = sha256(target) if exists else None
        expected_hash = item["sha256"].lower()
        expected_size = item.get("size")
        ok = exists and digest == expected_hash and (
            expected_size is None or size == expected_size
        )
        results.append({
            "path": item["path"], "exists": exists, "size": size,
            "sha256": digest, "ok": ok,
        })
    return results


def _download_once(url: str, partial: Path, expected_size: int | None) -> None:
    offset = partial.stat().st_size if partial.is_file() else 0
    if expected_size is not None and offset > expected_size:
        partial.unlink()
        offset = 0

    headers = {"User-Agent": "qwen3-tts-ncnn-assets/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", 200)
        append = offset > 0 and status == 206
        mode = "ab" if append else "wb"
        if offset and not append:
            print(f"server ignored Range for {partial.name}; restarting file")
        with partial.open(mode) as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)


def download(manifest: dict, root: Path, retries: int = 5) -> None:
    if retries <= 0:
        raise ValueError("retries must be positive")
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
        partial = target.with_name(target.name + ".part")
        for url in urls:
            for attempt in range(1, retries + 1):
                try:
                    offset = partial.stat().st_size if partial.is_file() else 0
                    action = "resuming" if offset else "downloading"
                    print(
                        f"{action} {item['path']} from {url}"
                        f" (attempt {attempt}/{retries}, offset={offset})",
                        flush=True,
                    )
                    _download_once(url, partial, item.get("size"))
                    size = partial.stat().st_size
                    expected_size = item.get("size")
                    if expected_size is not None and size != expected_size:
                        raise RuntimeError(
                            f"incomplete download: got {size}, expected {expected_size}"
                        )
                    if sha256(partial) != item["sha256"].lower():
                        partial.unlink(missing_ok=True)
                        raise RuntimeError("SHA-256 mismatch")
                    os.replace(partial, target)
                    error = None
                    break
                except Exception as exc:
                    error = exc
                    if attempt < retries:
                        delay = min(2 ** (attempt - 1), 8)
                        print(
                            f"retrying {item['path']} in {delay}s after: {exc}",
                            flush=True,
                        )
                        time.sleep(delay)
            if error is None:
                break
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
            # Stream multi-gigabyte model weights instead of materializing each
            # file in memory. ZipInfo keeps timestamps and permissions stable.
            with source.open("rb") as input_stream, archive.open(info, "w") as output_stream:
                shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "verify", "package"):
        command = subparsers.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--root", type=Path, required=True)
        if name == "download":
            command.add_argument("--retries", type=int, default=5)
        if name == "package":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.command == "download":
        download(manifest, args.root, retries=args.retries)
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
