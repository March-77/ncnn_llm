#!/usr/bin/env python3
"""Verify repeatability and prefix invariants of official Qwen3-TTS oracles."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


IDENTITY_KEYS = (
    "source_revision",
    "model_revision",
    "text",
    "assistant_text",
    "language",
    "speaker",
    "requested_frames",
    "internal_max_new_tokens",
    "actual_frames",
    "termination",
    "generation",
    "determinism",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    metadata = load_json(root / "metadata.json")
    trace = load_json(root / "trace_manifest.json")
    codes = np.load(root / "talker_codes_i32.npy", allow_pickle=False)
    hidden = np.load(root / "talker_hidden_f32.npy", allow_pickle=False)
    bpe = np.load(root / "bpe_input_ids.npy", allow_pickle=False)
    requested = int(metadata["requested_frames"])
    internal = int(metadata["internal_max_new_tokens"])
    frames = int(metadata["actual_frames"])
    if internal != requested + 1:
        raise ValueError(f"{root}: internal max {internal} does not equal requested+1 ({requested + 1})")
    if not 1 <= frames <= requested:
        raise ValueError(f"{root}: actual frames {frames} outside [1, {requested}]")
    if codes.shape != (frames, 16):
        raise ValueError(f"{root}: codes shape {codes.shape} does not match ({frames}, 16)")
    if hidden.shape[0] != frames:
        raise ValueError(f"{root}: hidden first dimension {hidden.shape[0]} does not match {frames}")
    termination = metadata["termination"]
    selected_count = frames + 1
    eos_selected = int(termination["lookahead_token"]) == int(termination["eos_token_id"])
    max_reached = selected_count == internal
    expected_reason = (
        "eos_at_max_boundary" if eos_selected and max_reached
        else "eos" if eos_selected
        else "max_frames" if max_reached
        else None
    )
    if expected_reason is None or termination.get("reason") != expected_reason:
        raise ValueError(f"{root}: inconsistent termination metadata: {termination}")
    derived = {
        "lookahead_step": frames,
        "selected_token_count": selected_count,
        "eos_selected": eos_selected,
        "max_new_tokens_reached": max_reached,
    }
    for key, value in derived.items():
        if termination.get(key) != value:
            raise ValueError(f"{root}: termination {key}={termination.get(key)!r}, expected {value!r}")
    allow_early_eos = bool(metadata.get("validation", {}).get("allow_early_eos", False))
    if frames < requested and not (allow_early_eos and eos_selected and not max_reached):
        raise ValueError(f"{root}: early termination is not a validated natural EOS")

    records = trace.get("records", [])
    talker_records = [record for record in records if record.get("kind") == "talker"]
    if [int(record["step"]) for record in talker_records] != list(range(frames + 1)):
        raise ValueError(f"{root}: Talker steps are not contiguous 0..{frames}")
    if talker_records[0].get("codec_ids") is not None:
        raise ValueError(f"{root}: Talker prefill unexpectedly has codec_ids")
    for step, record in enumerate(talker_records[1:], 1):
        entry = record.get("codec_ids")
        if not isinstance(entry, dict) or "path" not in entry:
            raise ValueError(f"{root}: Talker step {step} has no codec_ids tensor")
        traced = np.load(root / "trace" / entry["path"], allow_pickle=False)
        if not np.array_equal(traced, codes[step - 1].reshape(1, 16)):
            raise ValueError(f"{root}: Talker step {step} codec_ids mismatch frame {step - 1}")
    codepred_pairs = [
        (int(record["frame"]), int(record["stage"]))
        for record in records if record.get("kind") == "code_predictor"
    ]
    expected_pairs = [(frame, stage) for frame in range(frames) for stage in range(15)]
    if codepred_pairs != expected_pairs:
        raise ValueError(f"{root}: Code Predictor trace is not {frames}x15 frame-major")
    return {
        "root": root,
        "metadata": metadata,
        "trace": trace,
        "codes": codes,
        "hidden": hidden,
        "bpe": bpe,
    }


def identity(metadata: dict[str, Any], *, include_frames: bool) -> dict[str, Any]:
    result = {key: metadata.get(key) for key in IDENTITY_KEYS}
    if not include_frames:
        result.pop("requested_frames", None)
        result.pop("internal_max_new_tokens", None)
        result.pop("actual_frames", None)
        result.pop("termination", None)
    return result


def common_trace_records(run: dict[str, Any], frames: int) -> list[dict[str, Any]]:
    records = []
    for record in run["trace"].get("records", []):
        # Talker step N is the boundary forward that materializes frame N-1
        # and selects the next/stop token.  It is the same numeric forward in
        # a capped N-frame run and a longer run, but its token is labelled
        # lookahead in the former and selected in the latter.
        if record.get("kind") == "talker" and int(record["step"]) <= frames:
            normalized = copy.deepcopy(record)
            if int(record["step"]) == frames:
                normalized.pop("selected_token", None)
                normalized.pop("lookahead_token", None)
            records.append(normalized)
        elif record.get("kind") == "code_predictor" and int(record["frame"]) < frames:
            records.append(record)
    return records


def compare_exact(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "identity": identity(reference["metadata"], include_frames=True)
        == identity(candidate["metadata"], include_frames=True),
        "bpe_exact": np.array_equal(reference["bpe"], candidate["bpe"]),
        "codes_exact": np.array_equal(reference["codes"], candidate["codes"]),
        "hidden_exact": np.array_equal(reference["hidden"], candidate["hidden"]),
        "waveform_f32_exact": (reference["root"] / "waveform_f32.bin").read_bytes()
        == (candidate["root"] / "waveform_f32.bin").read_bytes(),
        "waveform_pcm16_exact": (reference["root"] / "waveform_pcm16.wav").read_bytes()
        == (candidate["root"] / "waveform_pcm16.wav").read_bytes(),
        "trace_exact": reference["trace"] == candidate["trace"],
    }
    return {
        "kind": "exact-repeat",
        "reference": str(reference["root"]),
        "candidate": str(candidate["root"]),
        "checks": checks,
        "passed": all(checks.values()),
    }


def compare_prefix(shorter: dict[str, Any], longer: dict[str, Any]) -> dict[str, Any]:
    frames = int(shorter["metadata"]["actual_frames"])
    longer_frames = int(longer["metadata"]["actual_frames"])
    if frames >= longer_frames:
        raise ValueError(f"prefix comparison requires shorter frames: {frames} >= {longer_frames}")
    if shorter["metadata"]["termination"]["reason"] != "max_frames":
        raise ValueError("prefix comparison requires the shorter run to be length-capped, not EOS-terminated")
    checks = {
        "identity_without_length": identity(shorter["metadata"], include_frames=False)
        == identity(longer["metadata"], include_frames=False),
        "bpe_exact": np.array_equal(shorter["bpe"], longer["bpe"]),
        "codes_prefix_exact": np.array_equal(shorter["codes"], longer["codes"][:frames]),
        "hidden_prefix_exact": np.array_equal(shorter["hidden"], longer["hidden"][:frames]),
        "trace_prefix_exact": common_trace_records(shorter, frames)
        == common_trace_records(longer, frames),
    }
    return {
        "kind": "prefix",
        "shorter": str(shorter["root"]),
        "longer": str(longer["root"]),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exact", type=Path, action="append", default=[])
    parser.add_argument("--prefix-of", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reference = load_run(args.reference)
    comparisons = [compare_exact(reference, load_run(path)) for path in args.exact]
    comparisons.extend(compare_prefix(reference, load_run(path)) for path in args.prefix_of)
    report = {
        "schema_version": 1,
        "reference": str(reference["root"]),
        "comparisons": comparisons,
        "passed": bool(comparisons) and all(item["passed"] for item in comparisons),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
