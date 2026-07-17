#!/usr/bin/env python3
"""Compare the deterministic Qwen3-TTS PyTorch and ncnn regression outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import wave

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_i32(path: Path) -> tuple[int, ...]:
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"unaligned int32 file: {path}")
    return struct.unpack(f"<{len(data) // 4}i", data)


def read_pcm16(path: Path) -> tuple[int, int, tuple[int, ...]]:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"expected mono PCM16 WAV: {path}")
        sample_rate = stream.getframerate()
        frames = stream.getnframes()
        data = stream.readframes(frames)
    return sample_rate, frames, struct.unpack(f"<{frames}h", data)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-codes", type=Path, required=True)
    parser.add_argument("--reference-wav", type=Path, required=True)
    parser.add_argument("--ncnn-codes", type=Path, required=True)
    parser.add_argument("--ncnn-wav", type=Path, required=True)
    parser.add_argument("--reference-float", type=Path)
    parser.add_argument("--ncnn-float", type=Path)
    parser.add_argument("--max-pcm-lsb", type=int, default=1)
    parser.add_argument("--max-float-abs", type=float, default=2e-3)
    parser.add_argument("--max-float-rmse", type=float, default=1e-4)
    parser.add_argument("--min-float-snr-db", type=float, default=50.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reference_codes = read_i32(args.reference_codes)
    ncnn_codes = read_i32(args.ncnn_codes)
    reference_rate, reference_frames, reference_pcm = read_pcm16(args.reference_wav)
    ncnn_rate, ncnn_frames, ncnn_pcm = read_pcm16(args.ncnn_wav)
    if (args.reference_float is None) != (args.ncnn_float is None):
        parser.error("--reference-float and --ncnn-float must be provided together")
    if len(reference_pcm) != len(ncnn_pcm):
        max_lsb = None
        equal_samples = 0
    else:
        differences = [abs(a - b) for a, b in zip(reference_pcm, ncnn_pcm)]
        max_lsb = max(differences, default=0)
        equal_samples = sum(value == 0 for value in differences)

    report = {
        "schema_version": 1,
        "codes": {
            "count": len(ncnn_codes),
            "exact": reference_codes == ncnn_codes,
            "reference_sha256": sha256(args.reference_codes),
            "ncnn_sha256": sha256(args.ncnn_codes),
        },
        "audio": {
            "sample_rate": ncnn_rate,
            "samples": ncnn_frames,
            "shape_equal": (reference_rate, reference_frames) == (ncnn_rate, ncnn_frames),
            "max_pcm_lsb": max_lsb,
            "max_pcm_lsb_allowed": args.max_pcm_lsb,
            "equal_samples": equal_samples,
            "reference_sha256": sha256(args.reference_wav),
            "ncnn_sha256": sha256(args.ncnn_wav),
        },
    }
    float_passed = True
    if args.reference_float is not None and args.ncnn_float is not None:
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            parser.error(f"NumPy is required only for float waveform comparison: {exc}")
        reference_float = np.fromfile(args.reference_float, dtype="<f4").astype(np.float64)
        ncnn_float = np.fromfile(args.ncnn_float, dtype="<f4").astype(np.float64)
        shape_equal = reference_float.shape == ncnn_float.shape
        if shape_equal:
            error = ncnn_float - reference_float
            max_abs = float(np.max(np.abs(error), initial=0.0))
            rmse = float(np.sqrt(np.mean(np.square(error)))) if error.size else 0.0
            signal_rms = float(np.sqrt(np.mean(np.square(reference_float)))) if reference_float.size else 0.0
            snr_db = math.inf if rmse == 0.0 else (-math.inf if signal_rms == 0.0 else 20.0 * math.log10(signal_rms / rmse))
        else:
            max_abs = None
            rmse = None
            snr_db = None
        report["float_audio"] = {
            "shape_equal": shape_equal,
            "samples": int(ncnn_float.size),
            "max_abs": max_abs,
            "max_abs_allowed": args.max_float_abs,
            "rmse": rmse,
            "rmse_allowed": args.max_float_rmse,
            "snr_db": snr_db,
            "snr_db_minimum": args.min_float_snr_db,
            "reference_sha256": sha256(args.reference_float),
            "ncnn_sha256": sha256(args.ncnn_float),
        }
        float_passed = bool(
            shape_equal
            and max_abs is not None
            and max_abs <= args.max_float_abs
            and rmse is not None
            and rmse <= args.max_float_rmse
            and snr_db is not None
            and snr_db >= args.min_float_snr_db
        )
    report["passed"] = bool(
        report["codes"]["exact"]
        and report["audio"]["shape_equal"]
        and max_lsb is not None
        and max_lsb <= args.max_pcm_lsb
        and float_passed
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
