# Qwen3-TTS 0.6B CustomVoice

This directory contains the reproducible pnnx conversion, C++/ncnn runtime
integration, and strict regression fixture for Tencent/ncnn#6791.  Runtime
inference does not import Python, PyTorch, or Transformers.

## Pinned checkpoint

- Model: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- Revision: `85e237c12c027371202489a0ec509ded67b5e4b5`
- License: Apache-2.0
- Per-file sizes and SHA-256 values: `checkpoint.json`
- Converted package: `https://huggingface.co/helloworldzzr/Qwen3-TTS-0.6B-ncnn`
- Download manifest: `assets.json`

The converter produces a self-contained package with the talker prefill/decode
graphs, 15 fixed-shape codebook predictor graphs, audio decoder, C++ frontend
weights, tokenizer, `model.json`, and `conversion.json` receipt.

## Conversion

```bash
python models/qwen3-tts/convert.py \
  --checkpoint /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --output /path/to/qwen3-tts-ncnn \
  --work /path/to/qwen3-tts-work \
  --pnnx /path/to/pnnx \
  --device cpu --frames 25
```

Use `--resume` after an interrupted conversion.  The converter supplies
explicit input shapes for every pnnx graph and rejects packages containing
residual `pnnx.*` or `Tensor.*` runtime layers.

## Build and run

```bash
cmake -S . -B build -DNCNN_SOURCE_DIR=/path/to/ncnn
cmake --build build --target qwen3_tts_main -j

build/qwen3_tts_main \
  --model /path/to/qwen3-tts-ncnn/model.json \
  --frames 2 \
  --text-file models/qwen3-tts/testdata/prompt.txt \
  --speaker Ryan --language English \
  --out output.wav --codes output-codes-i32.bin --threads 8
```

The same command was executed with native WSL/Linux and native Windows builds.
Both platforms produced byte-identical ncnn WAV and code files.

`--device cpu` is intentional: the reference backend is part of the test
vector. CUDA can be used for conversion experiments, but its greedy result must
be labeled separately.

## Strict parity fixtures

The committed fixture uses two 12 Hz frames, the English prompt in
`testdata/prompt.txt`, speaker `Ryan`, and greedy generation.  All 32 generated
audio codes match PyTorch exactly.  The final mono PCM16 waveform has 3,840
samples at 24 kHz; all samples are within one integer PCM LSB of the PyTorch
decoder result, and 3,732 samples are identical.  The one-LSB allowance only
accounts for the final float-to-PCM16 rounding boundary.

```bash
python models/qwen3-tts/compare.py \
  --reference-codes models/qwen3-tts/testdata/pytorch-exact-2f-codes-i32.bin \
  --reference-wav models/qwen3-tts/testdata/pytorch-exact-2f.wav \
  --ncnn-codes models/qwen3-tts/testdata/ncnn-wsl-exact-2f-codes-i32.bin \
  --ncnn-wav models/qwen3-tts/testdata/ncnn-wsl-exact-2f.wav
```

A retained 25-frame CPU reference now covers 400 autoregressive audio codes and
48,000 PCM16 samples. Native Windows ncnn matches all 400 codes exactly; the
decoded waveform differs by at most one PCM LSB, with 47,859 samples identical.
The machine-readable report is
`evidence/windows/compare-cpu-25f.json`.

The retained long-sequence code fixtures also match exactly at 64 frames
(1,024 codes) and 128 frames (2,048 codes). These are explicitly forced
post-EOS, codes-only numerical stress tests; reproduce them with
`--codes-only --ignore-eos`. Their reports are
`evidence/windows/compare-cpu-64f-codes.json` and
`evidence/windows/compare-cpu-128f-codes.json`.

For production synthesis with a 128-frame maximum, both implementations stop
before codec EOS at frame 54. All 864 valid codes match, and the 103,680-sample
waveform differs by at most one PCM LSB, with 103,372 identical samples. See
`evidence/windows/compare-cpu-eos-54f.json`.

An adversarial rerun also found that PyTorch CPU and PyTorch CUDA first choose
different greedy tokens at frame 6, codebook 11. CPU selects token `1628` with
a margin of about `0.01893`; CUDA selects token `315` with a margin of about
`0.00639`. ncnn matches the CPU logits and all 25 CPU-reference frames. This is
why `device=cpu` is pinned in the strict contract instead of treating CUDA as
an interchangeable reference backend. See `docs/parity-contract.md`.

```bash
python models/qwen3-tts/compare.py \
  --reference-codes models/qwen3-tts/testdata/pytorch-cpu-exact-25f-codes-i32.bin \
  --reference-wav models/qwen3-tts/testdata/pytorch-cpu-exact-25f.wav \
  --ncnn-codes models/qwen3-tts/testdata/ncnn-windows-exact-25f-codes-i32.bin \
  --ncnn-wav models/qwen3-tts/testdata/ncnn-windows-exact-25f.wav
```

Use `--codes-only` to skip the decoder during diagnostics. `--ignore-eos` is
accepted only together with `--codes-only`; its output may contain special
Talker tokens and must never be decoded as audio.

## Evidence

`evidence/` contains the official PyTorch log, pnnx conversion logs, native WSL
and Windows runtime logs, and machine-readable comparison reports.  Model
weights are intentionally hosted separately and verified through
`conversion.json`; they are not committed to git.
