#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qwen_tts import Qwen3TTSModel
from export_qwen3_tts_talker_next import build_nonstream_prefill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--text-file", default="")
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--speaker", default="Vivian")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--decision-trace", default="")
    ap.add_argument("--codes-only", action="store_true")
    ap.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Continue after codec EOS for numerical diagnostics only; output is not decodable audio.",
    )
    args = ap.parse_args()
    if args.frames <= 0:
        ap.error("--frames must be positive")
    if args.ignore_eos and not args.codes_only:
        ap.error("--ignore-eos requires --codes-only")

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").rstrip("\r\n")
    else:
        text = args.text
    if not text:
        raise ValueError("--text or --text-file is required")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.prefix or f"talker_loop_{args.frames}f"

    torch.manual_seed(1234)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    tts = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=args.device,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    talker = tts.model.talker
    prefill, tts_pad_embed = build_nonstream_prefill(tts, text, args.language, args.speaker)

    seq = prefill.detach().float()
    all_codes = []
    decision_trace = []

    with torch.inference_mode():
        for frame in range(args.frames):
            hidden = talker.model(inputs_embeds=seq)[0]
            logits = talker.codec_head(hidden)
            main = torch.argmax(logits[:, -1, :], dim=-1)
            if args.decision_trace:
                values, indices = torch.topk(logits[0, -1, :].float(), k=5)
                decision_trace.append({
                    "frame": frame,
                    "codebook": 0,
                    "token": int(main.item()),
                    "top_ids": indices.cpu().tolist(),
                    "top_logits": values.cpu().tolist(),
                    "margin": float((values[0] - values[1]).item()),
                })
            if (
                int(main.item()) == talker.config.codec_eos_token_id
                and not args.ignore_eos
            ):
                print(
                    f"codec_eos frame={frame} token={int(main.item())}",
                    flush=True,
                )
                break

            pred = talker.code_predictor.generate(
                inputs_embeds=torch.cat((hidden[:, -1:, :], talker.get_input_embeddings()(main[:, None])), dim=1),
                max_new_tokens=talker.config.num_code_groups - 1,
                do_sample=False,
                output_hidden_states=True,
                output_scores=bool(args.decision_trace),
                return_dict_in_generate=True,
            )
            frame_codes = torch.cat((main[:, None], pred.sequences), dim=-1)
            if args.decision_trace:
                for step, scores in enumerate(pred.scores):
                    values, indices = torch.topk(scores[0].float(), k=5)
                    decision_trace.append({
                        "frame": frame,
                        "codebook": step + 1,
                        "token": int(frame_codes[0, step + 1].item()),
                        "top_ids": indices.cpu().tolist(),
                        "top_logits": values.cpu().tolist(),
                        "margin": float((values[0] - values[1]).item()),
                    })
            all_codes.append(frame_codes.detach().cpu().numpy().astype(np.int32).reshape(-1))

            if (frame + 1) % 10 == 0 or frame + 1 == args.frames:
                print(f"generated_codes {frame + 1}", flush=True)

            if frame + 1 < args.frames:
                pieces = [talker.get_input_embeddings()(frame_codes[:, :1])]
                for i in range(talker.config.num_code_groups - 1):
                    pieces.append(talker.code_predictor.get_input_embeddings()[i](frame_codes[:, i + 1:i + 2]))
                next_embed = torch.cat(pieces, dim=1).sum(1, keepdim=True) + tts_pad_embed
                seq = torch.cat((seq, next_embed), dim=1).detach().float()

        if not all_codes:
            raise RuntimeError("model emitted codec EOS before any audio frame")
        codes_np = np.stack(all_codes, axis=0).astype(np.int32)
        codes_np.tofile(out_dir / f"{prefix}_codes_ref_i32.bin")
        np.save(out_dir / f"{prefix}_codes_ref.npy", codes_np)

        group_min = codes_np.min(axis=0).tolist()
        group_max = codes_np.max(axis=0).tolist()
        print("code_group_min", group_min, flush=True)
        print("code_group_max", group_max, flush=True)

        if not args.codes_only:
            codes_tensor = torch.from_numpy(codes_np).to(talker.device)
            wavs, sr = tts.model.speech_tokenizer.decode([{"audio_codes": codes_tensor}])

    if args.codes_only:
        wav = None
        sr = None
    else:
        wav = np.asarray(wavs[0], dtype=np.float32)
        wav.tofile(out_dir / f"{prefix}_wav_ref_f32.bin")

    meta = {
        "requested_frames": args.frames,
        "frames": int(codes_np.shape[0]),
        "codes_shape": list(codes_np.shape),
        "wav_shape": None if wav is None else list(wav.shape),
        "sample_rate": None if sr is None else int(sr),
        "text": text,
        "language": args.language,
        "speaker": args.speaker,
        "device": args.device,
        "torch_version": torch.__version__,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "attention_implementation": "eager",
        "generation": "greedy",
        "ignore_eos": args.ignore_eos,
        "prefix": prefix,
    }
    (out_dir / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.decision_trace:
        trace_path = Path(args.decision_trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(
            json.dumps(decision_trace, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
