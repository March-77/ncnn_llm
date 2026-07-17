#!/usr/bin/env python3
"""Fail a strict-parity build when unsafe compiler flags are present."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


FORBIDDEN = {
    "fast_math": re.compile(r"(?<!\S)-ffast-math(?!\S)"),
    "ofast": re.compile(r"(?<!\S)-Ofast(?!\S)"),
    "msvc_fp_fast": re.compile(r"(?<!\S)/fp:fast(?!\S)", re.IGNORECASE),
    "openmp": re.compile(r"(?<!\S)(?:-fopenmp(?:=[^\s]+)?|/openmp(?::[^\s]+)?)(?!\S)", re.IGNORECASE),
    "x86_runtime_isa": re.compile(
        r"(?<!\S)(?:-mavx[^\s]*|-mfma|-mf16c|/arch:AVX[^\s]*)(?!\S)", re.IGNORECASE
    ),
    "arm_runtime_isa": re.compile(r"(?<!\S)-march=armv8\.[2-9][^\s]*(?!\S)", re.IGNORECASE),
    "native_cpu": re.compile(r"(?<!\S)(?:-march|-mcpu)=native(?!\S)", re.IGNORECASE),
}

RUNTIME_ISA_FLAGS = {"arm_runtime_isa", "x86_runtime_isa"}

# ncnn intentionally compiles a small set of architecture-dispatch translation
# units with stronger ISA flags.  Those per-source flags are safe because ncnn's
# runtime dispatcher only calls them on capable CPUs.  Keep this allow-list tied
# to both the canonical ncnn source root and the specialized source filename so
# a project-wide -march/-mavx flag still fails on ordinary ncnn or project files.
NCNN_SPECIALIZED_SOURCES = {
    "arm_runtime_isa": (
        "arm",
        re.compile(
            r"_(?:asimd(?:hp|dp|fhm)?|bf16|i8mm|sve(?:2)?(?:bf16|i8mm|f32mm)?|vfpv4)\."
            r"(?:c|cc|cpp|cxx|s)$",
            re.IGNORECASE,
        ),
    ),
    "x86_runtime_isa": (
        "x86",
        re.compile(
            r"_(?:sse2|avx(?:2|512(?:vnni|bf16|fp16)?|vnni(?:int8|int16)?|neconvert)?|"
            r"fma|f16c|xop|amx)\.(?:c|cc|cpp|cxx|s)$",
            re.IGNORECASE,
        ),
    ),
}


def command_text(entry: dict) -> str:
    if "arguments" in entry:
        return " ".join(str(value) for value in entry["arguments"])
    return str(entry.get("command", ""))


def source_path(entry: dict, compile_commands: Path) -> Path:
    source = Path(str(entry.get("file", "")))
    if not source.is_absolute():
        directory = Path(str(entry.get("directory", compile_commands.parent)))
        source = directory / source
    return source.resolve(strict=False)


def ncnn_specialized_source(
    flag: str,
    source: Path,
    ncnn_source_root: Path | None,
    ncnn_binary_root: Path | None,
) -> bool:
    if flag not in RUNTIME_ISA_FLAGS:
        return False

    relative = None
    for candidate in (ncnn_source_root, ncnn_binary_root):
        if candidate is None:
            continue
        try:
            relative = source.resolve(strict=False).relative_to(candidate.resolve(strict=False))
            break
        except ValueError:
            continue
    if relative is None:
        return False

    arch, filename_pattern = NCNN_SPECIALIZED_SOURCES[flag]
    parts = relative.parts
    return (
        len(parts) >= 4
        and parts[:3] == ("src", "layer", arch)
        and filename_pattern.search(parts[-1]) is not None
    )


def audit(
    path: Path,
    *,
    ncnn_source_root: Path | None = None,
    ncnn_binary_root: Path | None = None,
) -> dict:
    entries = json.loads(path.read_text(encoding="utf-8"))
    violations = []
    allowed_exceptions = []
    for entry in entries:
        command = command_text(entry)
        matched = [name for name, pattern in FORBIDDEN.items() if pattern.search(command)]
        source = source_path(entry, path)
        rejected = []
        for name in matched:
            if ncnn_specialized_source(name, source, ncnn_source_root, ncnn_binary_root):
                allowed_exceptions.append({
                    "file": str(source),
                    "flag": name,
                    "reason": "ncnn architecture-dispatch source",
                })
            else:
                rejected.append(name)
        if rejected:
            violations.append({
                "file": str(source),
                "flags": rejected,
                "command": command,
            })
    return {
        "schema_version": 2,
        "compile_commands": str(path),
        "ncnn_source_root": str(ncnn_source_root.resolve(strict=False)) if ncnn_source_root else None,
        "ncnn_binary_root": str(ncnn_binary_root.resolve(strict=False)) if ncnn_binary_root else None,
        "commands_checked": len(entries),
        "passed": not violations,
        "allowed_exceptions": allowed_exceptions,
        "violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-commands", type=Path, required=True)
    parser.add_argument("--ncnn-source-root", type=Path)
    parser.add_argument("--ncnn-binary-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not args.compile_commands.is_file():
        parser.error(f"missing compile database: {args.compile_commands}")
    if args.ncnn_source_root is not None and not args.ncnn_source_root.is_dir():
        parser.error(f"missing ncnn source root: {args.ncnn_source_root}")
    if args.ncnn_binary_root is not None and not args.ncnn_binary_root.is_dir():
        parser.error(f"missing ncnn binary root: {args.ncnn_binary_root}")
    report = audit(
        args.compile_commands.resolve(),
        ncnn_source_root=args.ncnn_source_root.resolve() if args.ncnn_source_root else None,
        ncnn_binary_root=args.ncnn_binary_root.resolve() if args.ncnn_binary_root else None,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
