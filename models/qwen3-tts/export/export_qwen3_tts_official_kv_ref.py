#!/usr/bin/env python3
"""Generate conformance data through Qwen3-TTS's official KV-cache path.

Unlike ``export_qwen3_tts_long_ref.py``, this tool does not rebuild the entire
Talker prefix for every frame. It invokes the pinned public implementation's
``Qwen3TTSForConditionalGeneration.generate`` method and records tensors from
its real DynamicCache prefill/decode calls.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Iterable


# Thread-pool environment variables must be set before NumPy/PyTorch are
# imported.  Callers may override them explicitly, but the conformance default
# is deliberately single-threaded on every supported CPU backend.
DETERMINISTIC_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
for _name, _value in DETERMINISTIC_ENV_DEFAULTS.items():
    os.environ.setdefault(_name, _value)

import numpy as np
import soundfile as sf
import torch

import qwen_tts
from qwen_tts import Qwen3TTSModel


PINNED_MODEL_REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"
PINNED_SOURCE_REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    value = tensor.detach().cpu()
    if value.is_floating_point():
        value = value.float()
    return value.numpy()


def top_tokens(logits: np.ndarray, count: int = 5) -> list[dict[str, float | int]]:
    flat = np.asarray(logits, dtype=np.float32).reshape(-1)
    # Stable sorting preserves torch.argmax's lowest-index tie behaviour.
    indices = np.argsort(-flat, kind="stable")[:count]
    return [{"token": int(index), "score": float(flat[index])} for index in indices]


def process_talker_logits(
    raw: np.ndarray,
    generated: list[int],
    *,
    repetition_penalty: float,
    suppress_begin: int,
    eos_token_id: int,
    min_new_tokens: int,
) -> np.ndarray:
    """Apply the pinned official greedy logits processors for audit traces."""

    processed = np.asarray(raw, dtype=np.float32).reshape(-1).copy()
    for token in set(generated):
        score = processed[token]
        processed[token] = (
            score * repetition_penalty if score < 0.0 else score / repetition_penalty
        )
    eos_score = processed[eos_token_id]
    processed[suppress_begin:] = -np.inf
    processed[eos_token_id] = eos_score
    if len(generated) < min_new_tokens:
        processed[eos_token_id] = -np.inf
    return processed


def annotate_selected_tokens(
    root: Path,
    records: list[dict[str, Any]],
    codes: np.ndarray,
    *,
    repetition_penalty: float,
    suppress_begin: int,
    eos_token_id: int,
    min_new_tokens: int,
) -> dict[str, int]:
    generated_main: list[int] = []
    talker_records = [record for record in records if record["kind"] == "talker"]
    expected_steps = list(range(codes.shape[0] + 1))
    actual_steps = [int(record["step"]) for record in talker_records]
    if actual_steps != expected_steps:
        raise RuntimeError(
            "expected one contiguous Talker record per emitted frame plus one lookahead: "
            f"expected={expected_steps} actual={actual_steps}"
        )

    lookahead_token: int | None = None
    for record in talker_records:
        step = int(record["step"])
        raw_path = root / record["logits_last"]["path"]
        raw = np.load(raw_path, allow_pickle=False)
        processed = process_talker_logits(
            raw,
            generated_main,
            repetition_penalty=repetition_penalty,
            suppress_begin=suppress_begin,
            eos_token_id=eos_token_id,
            min_new_tokens=min_new_tokens,
        )
        processed_path = raw_path.with_name("logits_processed_last.npy")
        np.save(processed_path, processed.reshape(1, 1, -1), allow_pickle=False)
        predicted = int(np.argmax(processed))
        record["predicted_token"] = predicted
        record["raw_top5"] = top_tokens(raw)
        record["processed_top5"] = top_tokens(processed)
        record["processed_logits_last"] = {
            "path": processed_path.relative_to(root).as_posix(),
            "shape": [1, 1, int(processed.size)],
            "dtype": "float32",
            "sha256": sha256(processed_path),
        }
        if step == codes.shape[0]:
            lookahead_token = predicted
            record["lookahead_token"] = predicted
            continue

        selected = int(codes[step, 0])
        record["selected_token"] = selected
        if predicted != selected:
            raise RuntimeError(
                f"official selected token mismatch at talker step {step}: "
                f"reconstructed={predicted} returned={selected}"
            )
        generated_main.append(selected)

    if lookahead_token is None:
        raise RuntimeError("missing final Talker lookahead token")

    if talker_records[0].get("codec_ids") is not None:
        raise RuntimeError("Talker prefill record unexpectedly contains codec_ids")
    for step, record in enumerate(talker_records[1:], 1):
        codec_entry = record.get("codec_ids")
        if not isinstance(codec_entry, dict) or "path" not in codec_entry:
            raise RuntimeError(f"Talker step {step} is missing codec_ids trace data")
        traced = np.load(root / codec_entry["path"], allow_pickle=False)
        expected = codes[step - 1].reshape(1, 16)
        if not np.array_equal(traced, expected):
            raise RuntimeError(f"Talker step {step} codec_ids do not match output frame {step - 1}")

    codepred_records = [record for record in records if record["kind"] == "code_predictor"]
    expected_pairs = [(frame, stage) for frame in range(codes.shape[0]) for stage in range(15)]
    actual_pairs = [(int(record["frame"]), int(record["stage"])) for record in codepred_records]
    if actual_pairs != expected_pairs:
        raise RuntimeError(
            "Code Predictor trace is not a complete frame-major 15-stage sequence: "
            f"expected_count={len(expected_pairs)} actual_count={len(actual_pairs)}"
        )

    for record in codepred_records:
        frame = int(record["frame"])
        stage = int(record["stage"])
        record["selected_token"] = int(codes[frame, stage + 1])
        logits_path = root / record["logits_last"]["path"]
        record["raw_top5"] = top_tokens(np.load(logits_path, allow_pickle=False))

    return {"lookahead_token": lookahead_token}


def cache_layers(cache: Any) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    """Return legacy ``(key, value)`` pairs across Transformers cache APIs."""

    if cache is None:
        return []
    if hasattr(cache, "to_legacy_cache"):
        return list(cache.to_legacy_cache())
    if isinstance(cache, (tuple, list)):
        return list(cache)

    layers = getattr(cache, "layers", None)
    if layers is None:
        raise TypeError(f"unsupported cache type: {type(cache)!r}")
    result = []
    for layer in layers:
        key = getattr(layer, "keys", None)
        value = getattr(layer, "values", None)
        if key is None:
            key = getattr(layer, "key_cache", None)
        if value is None:
            value = getattr(layer, "value_cache", None)
        if key is None or value is None:
            raise TypeError(f"unsupported cache layer type: {type(layer)!r}")
        result.append((key, value))
    return result


class TraceRecorder:
    def __init__(self, root: Path):
        self.root = root
        self.records: list[dict[str, Any]] = []
        self.handles = []
        self.current_talker_step = -1
        self.current_codepred_stage = 0
        self.current_talker_record: dict[str, Any] | None = None
        self.current_codepred_record: dict[str, Any] | None = None

    def save_tensor(self, relative: Path, tensor: torch.Tensor, newest_only: bool = False) -> dict[str, Any]:
        array = tensor_to_numpy(tensor)
        original_shape = list(array.shape)
        if newest_only and array.ndim >= 2:
            # Attention caches use [batch, heads, sequence, head_dim].
            array = array[..., -1:, :]
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, array, allow_pickle=False)
        actual = target if target.suffix == ".npy" else target.with_suffix(".npy")
        return {
            "path": actual.relative_to(self.root).as_posix(),
            "shape": list(array.shape),
            "original_shape": original_shape,
            "dtype": str(array.dtype),
            "sha256": sha256(actual),
        }

    def save_cache(self, directory: Path, cache: Any, newest_only: bool) -> dict[str, Any]:
        keys = []
        values = []
        original_shapes = []
        for layer_index, pair in enumerate(cache_layers(cache)):
            if len(pair) < 2:
                raise ValueError(f"cache layer {layer_index} has no key/value pair")
            key, value = pair[0], pair[1]
            # Transformers may allocate a DynamicCache whose layer slots are
            # still empty before the first prefill call.
            if key is None and value is None:
                continue
            if key is None or value is None:
                raise ValueError(f"cache layer {layer_index} has only one of key/value initialized")
            original_shapes.append({"key": list(key.shape), "value": list(value.shape)})
            if newest_only:
                key = key[..., -1:, :]
                value = value[..., -1:, :]
            keys.append(key)
            values.append(value)
        if not keys:
            return {"layers": 0, "original_shapes": [], "key": None, "value": None}
        return {
            "layers": len(keys),
            "newest_only": newest_only,
            "original_shapes": original_shapes,
            "key": self.save_tensor(directory / "keys.npy", torch.stack(keys, dim=0)),
            "value": self.save_tensor(directory / "values.npy", torch.stack(values, dim=0)),
        }

    def _talker_pre(self, _module, _args, kwargs):
        self.current_talker_step += 1
        self.current_codepred_stage = 0
        step = self.current_talker_step
        directory = Path("talker") / f"step_{step:04d}"
        record: dict[str, Any] = {"kind": "talker", "step": step, "inputs": {}}
        for name in ("input_ids", "inputs_embeds", "attention_mask", "position_ids", "cache_position"):
            value = kwargs.get(name)
            if isinstance(value, torch.Tensor):
                record["inputs"][name] = self.save_tensor(directory / f"input_{name}.npy", value)
        self.records.append(record)
        self.current_talker_record = record

    def _talker_post(self, _module, _args, _kwargs, output):
        if self.current_talker_record is None:
            raise RuntimeError("talker post-hook ran without a matching pre-hook")
        record = self.current_talker_record
        step = record["step"]
        directory = Path("talker") / f"step_{step:04d}"
        record["logits_last"] = self.save_tensor(directory / "logits_last.npy", output.logits[:, -1:, :])
        record["past_hidden"] = self.save_tensor(directory / "past_hidden.npy", output.past_hidden)
        record["cache"] = self.save_cache(directory / "cache", output.past_key_values, newest_only=step > 0)
        codec_ids = output.hidden_states[1] if output.hidden_states is not None else None
        if isinstance(codec_ids, torch.Tensor):
            record["codec_ids"] = self.save_tensor(directory / "codec_ids.npy", codec_ids)

    def _talker_rope_post(self, _module, _args, _kwargs, output):
        if self.current_talker_record is None or not isinstance(output, (tuple, list)) or len(output) != 2:
            return
        step = self.current_talker_record["step"]
        directory = Path("talker") / f"step_{step:04d}"
        self.current_talker_record["rope_cos"] = self.save_tensor(directory / "rope_cos.npy", output[0])
        self.current_talker_record["rope_sin"] = self.save_tensor(directory / "rope_sin.npy", output[1])

    def _talker_attention_pre(self, _module, _args, kwargs):
        if self.current_talker_record is None:
            return
        mask = kwargs.get("attention_mask")
        if isinstance(mask, torch.Tensor):
            step = self.current_talker_record["step"]
            directory = Path("talker") / f"step_{step:04d}"
            self.current_talker_record["causal_mask"] = self.save_tensor(
                directory / "causal_mask.npy", mask
            )

    def _codepred_pre(self, _module, _args, kwargs):
        stage = self.current_codepred_stage
        talker_step = self.current_talker_step
        directory = Path("code_predictor") / f"frame_{talker_step - 1:04d}" / f"stage_{stage:02d}"
        record: dict[str, Any] = {
            "kind": "code_predictor",
            "talker_step": talker_step,
            "frame": talker_step - 1,
            "stage": stage,
            "inputs": {},
        }
        for name in ("input_ids", "inputs_embeds", "attention_mask", "position_ids", "cache_position"):
            value = kwargs.get(name)
            if isinstance(value, torch.Tensor):
                record["inputs"][name] = self.save_tensor(directory / f"input_{name}.npy", value)
        if kwargs.get("past_key_values") is not None:
            record["input_cache"] = self.save_cache(
                directory / "input_cache", kwargs["past_key_values"], newest_only=stage > 0
            )
        self.records.append(record)
        self.current_codepred_record = record

    def _codepred_post(self, _module, _args, _kwargs, output):
        if self.current_codepred_record is None:
            raise RuntimeError("code predictor post-hook ran without a matching pre-hook")
        record = self.current_codepred_record
        stage = int(record["stage"])
        directory = Path("code_predictor") / f"frame_{int(record['frame']):04d}" / f"stage_{stage:02d}"
        record["logits_last"] = self.save_tensor(directory / "logits_last.npy", output.logits[:, -1:, :])
        record["cache"] = self.save_cache(
            directory / "cache", output.past_key_values, newest_only=stage > 0
        )
        self.current_codepred_stage += 1

    def _codepred_rope_post(self, _module, _args, _kwargs, output):
        if self.current_codepred_record is None or not isinstance(output, (tuple, list)) or len(output) != 2:
            return
        record = self.current_codepred_record
        directory = Path("code_predictor") / f"frame_{int(record['frame']):04d}" / f"stage_{int(record['stage']):02d}"
        record["rope_cos"] = self.save_tensor(directory / "rope_cos.npy", output[0])
        record["rope_sin"] = self.save_tensor(directory / "rope_sin.npy", output[1])

    def _codepred_attention_pre(self, _module, _args, kwargs):
        if self.current_codepred_record is None:
            return
        mask = kwargs.get("attention_mask")
        if isinstance(mask, torch.Tensor):
            record = self.current_codepred_record
            directory = Path("code_predictor") / f"frame_{int(record['frame']):04d}" / f"stage_{int(record['stage']):02d}"
            record["causal_mask"] = self.save_tensor(directory / "causal_mask.npy", mask)

    def install(self, talker) -> None:
        self.handles.extend([
            talker.register_forward_pre_hook(self._talker_pre, with_kwargs=True),
            talker.register_forward_hook(self._talker_post, with_kwargs=True),
            talker.model.rotary_emb.register_forward_hook(self._talker_rope_post, with_kwargs=True),
            talker.model.layers[0].self_attn.register_forward_pre_hook(
                self._talker_attention_pre, with_kwargs=True
            ),
            talker.code_predictor.register_forward_pre_hook(self._codepred_pre, with_kwargs=True),
            talker.code_predictor.register_forward_hook(self._codepred_post, with_kwargs=True),
            talker.code_predictor.model.rotary_emb.register_forward_hook(
                self._codepred_rope_post, with_kwargs=True
            ),
            talker.code_predictor.model.layers[0].self_attn.register_forward_pre_hook(
                self._codepred_attention_pre, with_kwargs=True
            ),
        ])

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Pinned local checkpoint directory or model id")
    parser.add_argument("--revision", default=PINNED_MODEL_REVISION)
    parser.add_argument("--out-dir", type=Path, required=True)
    frame_group = parser.add_mutually_exclusive_group(required=True)
    frame_group.add_argument(
        "--frames",
        type=int,
        help="Maximum number of complete 16-code codec frames to return",
    )
    frame_group.add_argument(
        "--max-new-tokens",
        type=int,
        dest="legacy_frames",
        help="Deprecated compatibility alias for --frames (not the internal HF token count)",
    )
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text")
    text_group.add_argument("--text-file", type=Path)
    parser.add_argument("--language", default="English")
    parser.add_argument("--speaker", default="Ryan")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--allow-early-eos",
        action="store_true",
        help="Accept fewer than --frames only when the final processed Talker lookahead is EOS",
    )
    args = parser.parse_args()

    requested_frames = args.frames if args.frames is not None else args.legacy_frames
    assert requested_frames is not None
    if requested_frames < 1:
        raise ValueError("--frames must be at least 1")
    # The prefill forward selects the first main code but has no codec_ids yet.
    # Each subsequent forward consumes one selected main code, runs the Code
    # Predictor and forms its complete 16-code frame.  HF therefore needs one
    # lookahead generation token to return N complete codec frames.
    internal_max_new_tokens = requested_frames + 1
    if args.device != "cpu":
        raise ValueError("strict conformance references must use --device cpu")
    if args.threads != 1:
        raise ValueError("strict conformance references must use --threads 1")
    text = args.text_file.read_text(encoding="utf-8").rstrip("\r\n") if args.text_file else args.text
    if not text:
        raise ValueError("reference text must not be empty")

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    local_checkpoint = Path(args.model).is_dir()
    runtime = Qwen3TTSModel.from_pretrained(
        args.model,
        revision=args.revision,
        local_files_only=local_checkpoint,
        device_map=args.device,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    runtime.model.eval()
    runtime.model.talker.rope_deltas = None
    runtime.model.talker.config.use_cache = True
    talker_config = runtime.model.config.talker_config
    talker_vocab_size = int(talker_config.vocab_size)
    eos_token_id = int(talker_config.codec_eos_token_id)
    suppress_begin = talker_vocab_size - 1024
    repetition_penalty = 1.05
    min_new_tokens = 2
    pinned_processor_values = {
        "vocab_size": 3072,
        "eos_token_id": 2150,
        "suppress_begin": 2048,
    }
    actual_processor_values = {
        "vocab_size": talker_vocab_size,
        "eos_token_id": eos_token_id,
        "suppress_begin": suppress_begin,
    }
    if actual_processor_values != pinned_processor_values:
        raise RuntimeError(
            "checkpoint Talker config does not match the pinned conformance processor values: "
            f"expected={pinned_processor_values} actual={actual_processor_values}"
        )
    runtime._validate_languages([args.language])
    runtime._validate_speakers([args.speaker])

    assistant_text = runtime._build_assistant_text(text)
    input_ids = runtime._tokenize_texts([assistant_text])
    input_ids_array = tensor_to_numpy(input_ids[0]).astype(np.int64, copy=False)
    np.save(args.out_dir / "bpe_input_ids.npy", input_ids_array, allow_pickle=False)

    recorder = TraceRecorder(args.out_dir / "trace")
    recorder.install(runtime.model.talker)
    try:
        with torch.inference_mode():
            codes_list, hidden_list = runtime.model.generate(
                input_ids=input_ids,
                instruct_ids=[None],
                languages=[args.language],
                speakers=[args.speaker],
                non_streaming_mode=True,
                max_new_tokens=internal_max_new_tokens,
                do_sample=False,
                top_k=1,
                top_p=1.0,
                temperature=1.0,
                subtalker_dosample=False,
                subtalker_top_k=1,
                subtalker_top_p=1.0,
                subtalker_temperature=1.0,
                repetition_penalty=1.05,
            )
    finally:
        recorder.close()

    codes = np.ascontiguousarray(tensor_to_numpy(codes_list[0]).astype("<i4", copy=False))
    hidden = np.ascontiguousarray(tensor_to_numpy(hidden_list[0]).astype("<f4", copy=False))
    if codes.ndim != 2 or codes.shape[1] != 16:
        raise RuntimeError(f"expected codes with shape [frames,16], got {list(codes.shape)}")
    if hidden.ndim != 2 or hidden.shape[0] != codes.shape[0]:
        raise RuntimeError(
            f"expected hidden shape [frames,hidden], got codes={list(codes.shape)} "
            f"hidden={list(hidden.shape)}"
        )
    if codes.shape[0] > requested_frames:
        raise RuntimeError(
            f"official generator returned {codes.shape[0]} frames above the requested maximum "
            f"of {requested_frames}"
        )
    annotations = annotate_selected_tokens(
        args.out_dir / "trace",
        recorder.records,
        codes,
        repetition_penalty=repetition_penalty,
        suppress_begin=suppress_begin,
        eos_token_id=eos_token_id,
        min_new_tokens=min_new_tokens,
    )
    lookahead_token = int(annotations["lookahead_token"])
    selected_token_count = int(codes.shape[0]) + 1
    eos_selected = lookahead_token == eos_token_id
    max_new_tokens_reached = selected_token_count == internal_max_new_tokens
    if eos_selected and max_new_tokens_reached:
        termination_reason = "eos_at_max_boundary"
    elif eos_selected:
        termination_reason = "eos"
    elif max_new_tokens_reached:
        termination_reason = "max_frames"
    else:
        raise RuntimeError(
            "official generation stopped without EOS and before max_new_tokens: "
            f"selected={selected_token_count} maximum={internal_max_new_tokens}"
        )
    if codes.shape[0] < requested_frames and not args.allow_early_eos:
        raise RuntimeError(
            f"expected exactly {requested_frames} codec frames, got {codes.shape[0]}; "
            "rerun with --allow-early-eos only when natural EOS is expected"
        )
    if codes.shape[0] < requested_frames and not eos_selected:
        raise RuntimeError(
            f"official generator stopped at {codes.shape[0]} of {requested_frames} frames "
            f"without an EOS lookahead: token={lookahead_token} eos={eos_token_id}"
        )

    with torch.inference_mode():
        wavs, sample_rate = runtime.model.speech_tokenizer.decode(
            [{"audio_codes": value} for value in codes_list]
        )
    waveform = np.ascontiguousarray(np.asarray(wavs[0], dtype="<f4"))
    np.save(args.out_dir / "talker_codes_i32.npy", codes, allow_pickle=False)
    codes.tofile(args.out_dir / "talker_codes_i32.bin")
    np.save(args.out_dir / "talker_hidden_f32.npy", hidden, allow_pickle=False)
    waveform.tofile(args.out_dir / "waveform_f32.bin")
    sf.write(args.out_dir / "waveform_pcm16.wav", waveform, int(sample_rate), subtype="PCM_16")

    trace_manifest = {"schema_version": 1, "records": recorder.records}
    (args.out_dir / "trace_manifest.json").write_text(
        json.dumps(trace_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    outputs = {}
    for name in (
        "bpe_input_ids.npy",
        "talker_codes_i32.npy",
        "talker_codes_i32.bin",
        "talker_hidden_f32.npy",
        "waveform_f32.bin",
        "waveform_pcm16.wav",
        "trace_manifest.json",
    ):
        path = args.out_dir / name
        outputs[name] = {"size": path.stat().st_size, "sha256": sha256(path)}

    metadata = {
        "schema_version": 1,
        "reference_semantics": "official-generation-mixin-dynamic-cache",
        "source_revision": PINNED_SOURCE_REVISION,
        "model": args.model,
        "model_revision": args.revision,
        "text": text,
        "assistant_text": assistant_text,
        "language": args.language,
        "speaker": args.speaker,
        "requested_frames": requested_frames,
        "internal_max_new_tokens": internal_max_new_tokens,
        "actual_frames": int(codes.shape[0]),
        "termination": {
            "reason": termination_reason,
            "lookahead_step": int(codes.shape[0]),
            "lookahead_token": lookahead_token,
            "eos_token_id": eos_token_id,
            "selected_token_count": selected_token_count,
            "eos_selected": eos_selected,
            "max_new_tokens_reached": max_new_tokens_reached,
        },
        "validation": {"allow_early_eos": bool(args.allow_early_eos)},
        "codes_shape": list(codes.shape),
        "hidden_shape": list(hidden.shape),
        "waveform_shape": list(waveform.shape),
        "sample_rate": int(sample_rate),
        "generation": {
            "non_streaming_mode": True,
            "do_sample": False,
            "subtalker_dosample": False,
            "repetition_penalty": repetition_penalty,
            "suppress_begin": suppress_begin,
            "eos_token_id": eos_token_id,
            "min_new_tokens": min_new_tokens,
        },
        "determinism": {"seed": args.seed, "threads": args.threads, "dtype": "float32", "attention": "eager"},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "qwen_tts": package_version("qwen-tts"),
            "transformers": package_version("transformers"),
            "qwen_tts_module": str(Path(qwen_tts.__file__).resolve()),
            "argv": sys.argv,
            "thread_environment": {
                name: os.environ.get(name) for name in DETERMINISTIC_ENV_DEFAULTS
            },
        },
        "outputs": outputs,
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
