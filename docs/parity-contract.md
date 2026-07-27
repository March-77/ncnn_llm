# Qwen3-TTS parity contract

This contract defines what must be measured before the Qwen3-TTS ncnn port is
described as matching the pinned PyTorch implementation. A short successful
sample is necessary, but it is not evidence of long autoregressive parity.

## Pinned inputs

- Model: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- Model revision: `85e237c12c027371202489a0ec509ded67b5e4b5`
- Source revision: `022e286b98fbec7e1e916cb940cdf532cd9f488e`
- Reference dtype: float32
- Canonical reference device: CPU
- Attention implementation: eager
- Generation mode: greedy
- Audio format: mono PCM16, 24,000 Hz, 1,920 samples per generated frame

The checkpoint files, converted assets, converter command, tool versions and
all output hashes must be recorded. Moving branch names such as `main` are not
valid revisions.

The reference device is part of the test vector, not an interchangeable
performance setting. PyTorch CPU and CUDA can choose different greedy tokens
when logits are nearly tied. A CUDA reference may be reported separately, but
it cannot silently replace the canonical CPU reference used for native
Windows/Linux parity.

## Test levels

1. Frontend parity compares token IDs exactly and prompt embedding shape plus
   per-row numeric error.
2. Teacher-forced component parity compares Talker prefill/decode, all 15 Code
   Predictor steps, the RVQ frontend and Speech Decoder without feeding ncnn
   decisions back into the next reference step.
3. Autoregressive parity feeds each implementation's own greedy decision into
   its next step. Production cases stop before the codec EOS frame. Optional
   64- and 128-frame post-EOS continuations are codes-only numerical stress
   tests and must be labeled as such.
4. Platform parity runs the same converted package on native Windows and native
   Linux with the same thread count and parity options.

## Pass criteria

- Token IDs and generated audio codes are element-for-element equal.
- The first differing code is reported as frame, codebook, expected ID and
  actual ID; reports also include the exact prefix and per-codebook mismatch
  counts.
- With equal codes, decoded sample rate and sample count are equal and PCM16
  differs by at most one integer LSB. The one-LSB allowance is only for the
  final float-to-PCM conversion boundary.
- Windows and Linux ncnn codes and PCM16 samples are byte-identical in the
  strict FP32 CPU preset.
- All model and converted files pass size and SHA-256 verification.
- A claimed reference records the PyTorch version, device, dtype, attention
  implementation, greedy settings and TF32 policy.

If a longer autoregressive case diverges, the port may be described as
functional and the passing prefix may be stated, but it must not be described
as strict long-sequence parity. The report must retain the first divergence,
top candidates and top-1/top-2 margin and distinguish a numerical branch change
from a shape, cache, position, mask or codebook-order defect.

The codec EOS token is not an audio code. Runtime synthesis must stop before
that frame and pass the actual generated frame count to the decoder.

## Strict runtime preset

- CPU execution
- one thread for the diagnostic rerun
- packing disabled
- fp16/bf16 storage and arithmetic disabled
- Vulkan disabled

Performance presets are measured separately and cannot replace the strict
parity preset.

## Failure behavior

Malformed manifests, absolute paths, package-root escapes, missing files,
invalid numeric configuration, wrong code shapes, out-of-range code IDs and
short hidden buffers are errors. A failed synthesis must not leave a result
that is reported as valid final audio.
