#include "qwen3_tts_generation.h"

#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>

float qwen3_tts_repetition_penalized_score(float score,
                                           bool token_seen,
                                           float repetition_penalty)
{
    if (!token_seen || repetition_penalty == 1.0f) return score;
    return score < 0.0f ? score * repetition_penalty : score / repetition_penalty;
}

int qwen3_tts_select_main_code_greedy(const float* logits,
                                      std::size_t logits_count,
                                      const std::vector<int32_t>& generated_main_codes,
                                      const Qwen3TTSGenerationConfig& config)
{
    if (!logits || config.vocab_size <= 0 ||
        logits_count < static_cast<std::size_t>(config.vocab_size) ||
        config.suppress_begin < 0 || config.suppress_begin > config.vocab_size ||
        config.eos_token_id < 0 || config.eos_token_id >= config.vocab_size ||
        config.min_new_tokens < 0 || !std::isfinite(config.repetition_penalty) ||
        config.repetition_penalty <= 0.0f)
    {
        return -1;
    }

    std::vector<unsigned char> seen(static_cast<std::size_t>(config.vocab_size), 0);
    for (int32_t token : generated_main_codes)
    {
        if (token >= 0 && token < config.vocab_size) seen[static_cast<std::size_t>(token)] = 1;
    }

    int best_token = -1;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int token = 0; token < config.vocab_size; token++)
    {
        const bool range_suppressed = token >= config.suppress_begin && token != config.eos_token_id;
        const bool eos_too_early = token == config.eos_token_id &&
                                   generated_main_codes.size() < static_cast<std::size_t>(config.min_new_tokens);
        if (range_suppressed || eos_too_early) continue;

        float score = logits[token];
        if (std::isnan(score)) continue;
        score = qwen3_tts_repetition_penalized_score(
            score, seen[static_cast<std::size_t>(token)] != 0, config.repetition_penalty);

        // Strict greater-than deliberately keeps the first token on ties,
        // which is the behaviour of torch.argmax used by the reference.
        if (score > best_score)
        {
            best_score = score;
            best_token = token;
        }
    }
    return best_token;
}

int16_t qwen3_tts_float_to_pcm16(float sample)
{
    if (std::isnan(sample)) return 0;
    if (sample >= 1.0f) return 32767;
    if (sample <= -1.0f) return -32768;
    return static_cast<int16_t>(std::floor(sample * 32768.0f));
}

bool qwen3_tts_parse_positive_int(const char* text, int& value)
{
    if (!text || !text[0]) return false;
    int parsed = 0;
    const char* end = text + std::strlen(text);
    const std::from_chars_result result = std::from_chars(text, end, parsed, 10);
    if (result.ec != std::errc() || result.ptr != end || parsed <= 0) return false;
    value = parsed;
    return true;
}

bool qwen3_tts_decoder_chunk_request_is_valid(int hidden_frames,
                                              int context_frames,
                                              int current_frames,
                                              int decoder_chunk_frames)
{
    if (hidden_frames < 0 || context_frames < 0 || current_frames <= 0 ||
        decoder_chunk_frames <= 0 || context_frames > decoder_chunk_frames)
    {
        return false;
    }
    if (current_frames > decoder_chunk_frames - context_frames) return false;
    return hidden_frames >= context_frames + current_frames;
}

bool qwen3_tts_codes_request_is_valid(const int32_t* codes,
                                      std::size_t codes_size,
                                      int frames,
                                      int codebooks,
                                      int vocab_size)
{
    if (!codes || frames <= 0 || codebooks <= 0 || vocab_size <= 0) return false;
    const std::size_t frame_count = static_cast<std::size_t>(frames);
    const std::size_t codebook_count = static_cast<std::size_t>(codebooks);
    if (frame_count > std::numeric_limits<std::size_t>::max() / codebook_count) return false;
    const std::size_t required = frame_count * codebook_count;
    if (codes_size < required) return false;
    for (std::size_t i = 0; i < required; i++)
    {
        if (codes[i] < 0 || codes[i] >= vocab_size) return false;
    }
    return true;
}

bool qwen3_tts_hidden_request_is_valid(std::size_t hidden_size,
                                       int hidden_frames,
                                       int hidden_dim)
{
    if (hidden_frames <= 0 || hidden_dim <= 0) return false;
    const std::size_t frame_count = static_cast<std::size_t>(hidden_frames);
    const std::size_t dimension = static_cast<std::size_t>(hidden_dim);
    if (frame_count > std::numeric_limits<std::size_t>::max() / dimension) return false;
    return hidden_size >= frame_count * dimension;
}
