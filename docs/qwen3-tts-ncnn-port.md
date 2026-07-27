# Porting Qwen3-TTS 0.6B CustomVoice to ncnn with strict autoregressive parity

> GitHub Discussion draft for [Tencent/ncnn#6791](https://github.com/Tencent/ncnn/issues/6791).
>
> Before publishing, replace `REPOSITORY_URL` and `CI_RUN_URL` with the public
> fork and the successful Windows/Linux workflow run.

Repository: `REPOSITORY_URL`

CI: `CI_RUN_URL`

## Result

This port converts `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` with pnnx and runs
text-to-waveform inference through a C++20/ncnn executable. The deployed
runtime does not import Python, PyTorch, Transformers, or the reference Qwen
package.

For the pinned CPU reference and the prompt `Hello, welcome to Qwen text to
speech.` with speaker `Ryan` and language `English`:

| Case | Purpose | Codec parity | PCM16 parity |
| --- | --- | ---: | ---: |
| 2 frames | cross-platform smoke test | 32/32 exact | 3,840 samples, max 1 LSB |
| 25 frames | autoregressive regression | 400/400 exact | 48,000 samples, max 1 LSB |
| EOS at frame 54 | production stopping behavior | 864/864 exact | 103,680 samples, max 1 LSB |
| 64 frames | post-EOS numerical stress | 1,024/1,024 exact | codes only |
| 128 frames | post-EOS numerical stress | 2,048/2,048 exact | codes only |

The 64- and 128-frame cases deliberately ignore codec EOS. They are useful for
finding accumulated numerical or cache errors, but their output is not valid
audio and the runtime permits this mode only with `--codes-only`.

## Reproducibility contract

The checkpoint and reference implementation are pinned independently:

- checkpoint: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- checkpoint revision: `85e237c12c027371202489a0ec509ded67b5e4b5`
- Qwen3-TTS source revision: `022e286b98fbec7e1e916cb940cdf532cd9f488e`
- reference dtype: float32
- reference device: CPU
- attention implementation: eager
- generation: greedy
- TF32: disabled

`models/qwen3-tts/checkpoint.json` records the size and SHA-256 of every
required checkpoint file. `conversion.json` records every produced ncnn asset,
the conversion inputs, and hashes. Moving branch names are not accepted as
revisions.

CPU is part of the reference vector rather than a performance preference. An
adversarial CPU-versus-CUDA run found the first greedy branch difference at
frame 6, codebook 11. CPU selected token 1628 with a top-1/top-2 margin of
0.0189285; CUDA selected token 315 with a margin of 0.0063896. ncnn follows the
CPU reference exactly. The complete top-five decision data is retained in
`models/qwen3-tts/evidence/pytorch/cpu-vs-cuda-greedy-divergence.json`.

## Runtime decomposition

The package separates the model into components with explicit tensor
contracts:

1. The C++ frontend tokenizes text, builds the CustomVoice prompt, and executes
   the exported text and codec embedding graphs.
2. Talker prefill consumes the full prompt and initializes the autoregressive
   state.
3. Talker decode produces the next main codec token.
4. The Code Predictor produces the remaining 15 codebooks for each frame.
5. The RVQ frontend and Speech Decoder turn valid codec frames into 24 kHz mono
   audio.

The Code Predictor uses 15 fixed sequence-length ncnn graphs. This costs more
package space than a shared-cache experiment but preserves the exact CPU
reference decisions. A faster shared-KV prototype was rejected after it
diverged at frame 10, codebook 7.

The Talker codec EOS token is a control token, not an audio code. Production
generation stops before that frame and passes the actual frame count, rather
than the requested maximum, into the audio decoder. This matters for normal
prompts: the retained 128-frame-maximum case naturally emits EOS at frame 54.

## Convert

First verify the pinned official checkpoint:

```bash
python models/qwen3-tts/download_checkpoint.py verify \
  --manifest models/qwen3-tts/checkpoint.json \
  --root /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

Then run the resumable converter:

```bash
python models/qwen3-tts/convert.py \
  --checkpoint /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --output /path/to/qwen3-tts-ncnn \
  --work /path/to/qwen3-tts-work \
  --pnnx /path/to/pnnx \
  --device cpu \
  --frames 25
```

The converter supplies explicit pnnx input shapes, requires FP32 graphs, checks
that shared binaries are identical where expected, and rejects residual
`pnnx.*` or `Tensor.*` runtime layers. `--resume` reuses complete stages after
an interrupted conversion.

## Build

Use an installed ncnn source tree:

```bash
cmake -S . -B build -G Ninja \
  -DNCNN_SOURCE_DIR=/path/to/ncnn \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The repository workflow performs the same configure, build, test, and install
sequence on `ubuntu-latest` and `windows-latest`.

## Run

```bash
build/qwen3_tts_main \
  --model /path/to/qwen3-tts-ncnn/model.json \
  --frames 128 \
  --text-file models/qwen3-tts/testdata/prompt.txt \
  --speaker Ryan \
  --language English \
  --out output.wav \
  --codes output-codes-i32.bin \
  --threads 8
```

`--frames` is a maximum. Normal synthesis may stop earlier at codec EOS. For a
codes-only numerical investigation, use `--codes-only`; the additional
`--ignore-eos` switch is intentionally rejected unless codes-only mode is
active.

## Verify parity

The comparison tool requires codec tokens to be element-for-element equal. It
reports the first mismatch by frame and codebook, the exact matching prefix,
and mismatch counts for all 16 codebooks. When audio is supplied, sample rate
and length must match and PCM16 may differ by at most one integer LSB at the
final float-to-PCM boundary.

```bash
python models/qwen3-tts/compare.py \
  --reference-codes models/qwen3-tts/testdata/pytorch-cpu-exact-25f-codes-i32.bin \
  --reference-wav models/qwen3-tts/testdata/pytorch-cpu-exact-25f.wav \
  --ncnn-codes models/qwen3-tts/testdata/ncnn-windows-exact-25f-codes-i32.bin \
  --ncnn-wav models/qwen3-tts/testdata/ncnn-windows-exact-25f.wav
```

Machine-readable reports and runtime logs live under
`models/qwen3-tts/evidence/`. Model weights are hosted separately and are not
committed to git.

## Lessons from adversarial review

- A two-frame sample proves graph wiring, but not autoregressive stability.
- A backend label such as “PyTorch” is insufficient when CPU and CUDA can take
  different greedy branches near a tie.
- EOS must be tested as part of the model protocol; decoding a control token as
  an audio code turns an otherwise correct long run into a failure.
- Faster cache layouts need end-to-end greedy comparison, not only
  teacher-forced tensor tolerances.
- Failure reports should retain top candidates and margins so a numerical
  branch change is distinguishable from a mask, position, cache, shape, or
  codebook-order bug.

The detailed pass criteria and failure behavior are documented in
`docs/parity-contract.md`.
