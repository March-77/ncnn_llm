#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Host-side generation settings for the first Qwen3-TTS codec codebook.
// Defaults match Qwen3-TTS-12Hz-0.6B-CustomVoice at the pinned checkpoint.
struct Qwen3TTSGenerationConfig {
    int vocab_size = 3072;
    int suppress_begin = 2048;
    int eos_token_id = 2150;
    int min_new_tokens = 2;
    float repetition_penalty = 1.05f;
};

// Match transformers.RepetitionPenaltyLogitsProcessor for a single score.
// A token is penalized once when it has appeared at least once in the current
// generated sequence: negative scores are multiplied and non-negative scores
// are divided by the penalty.
float qwen3_tts_repetition_penalized_score(float score,
                                           bool token_seen,
                                           float repetition_penalty);

// Apply the official greedy logits processors and return the lowest-index
// maximum, matching torch.argmax tie behaviour. Returns -1 when the inputs or
// configuration are invalid, or when no finite/selectable token remains.
int qwen3_tts_select_main_code_greedy(const float* logits,
                                      std::size_t logits_count,
                                      const std::vector<int32_t>& generated_main_codes,
                                      const Qwen3TTSGenerationConfig& config);

// Match libsndfile's float32 -> signed PCM16 conversion used by soundfile.
// Values are clipped to [-1, 1], scaled by 32768 and rounded toward negative
// infinity. NaN is converted to silence.
int16_t qwen3_tts_float_to_pcm16(float sample);

// Parse a complete base-10 positive integer without atoi-style partial or
// overflow acceptance. Used by the public CLI for frame/thread counts.
bool qwen3_tts_parse_positive_int(const char* text, int& value);

// Validate the fixed decoder window without integer overflow. For the pinned
// 325-frame decoder with 25 context frames, current-frame requests 299 and
// 300 are valid while 301 must fail closed.
bool qwen3_tts_decoder_chunk_request_is_valid(int hidden_frames,
                                              int context_frames,
                                              int current_frames,
                                              int decoder_chunk_frames);

// Validate a frame-major [frames, codebooks] codec buffer before embedding
// lookup. The function rejects overflow, short buffers and out-of-vocabulary
// IDs so malformed runtime inputs cannot index outside the weight tables.
bool qwen3_tts_codes_request_is_valid(const int32_t* codes,
                                      std::size_t codes_size,
                                      int frames,
                                      int codebooks,
                                      int vocab_size);

// Validate a frame-major [hidden_frames, hidden_dim] float buffer before it is
// copied into the fixed decoder window.
bool qwen3_tts_hidden_request_is_valid(std::size_t hidden_size,
                                       int hidden_frames,
                                       int hidden_dim);
