#include "tts/qwen3_tts_generation.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

#define CHECK(condition)                                                                      \
    do                                                                                         \
    {                                                                                          \
        if (!(condition))                                                                      \
        {                                                                                      \
            std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ << ": "          \
                      << #condition << '\n';                                                   \
            return false;                                                                      \
        }                                                                                      \
    } while (false)

bool nearly_equal(float a, float b)
{
    return std::fabs(a - b) <= 1e-6f;
}

Qwen3TTSGenerationConfig small_config()
{
    Qwen3TTSGenerationConfig config;
    config.vocab_size = 8;
    config.suppress_begin = 5;
    config.eos_token_id = 6;
    config.min_new_tokens = 2;
    config.repetition_penalty = 2.0f;
    return config;
}

bool test_repetition_penalty_matches_transformers()
{
    CHECK(nearly_equal(qwen3_tts_repetition_penalized_score(4.0f, true, 2.0f), 2.0f));
    CHECK(nearly_equal(qwen3_tts_repetition_penalized_score(-4.0f, true, 2.0f), -8.0f));
    CHECK(nearly_equal(qwen3_tts_repetition_penalized_score(4.0f, false, 2.0f), 4.0f));
    CHECK(nearly_equal(qwen3_tts_repetition_penalized_score(0.0f, true, 2.0f), 0.0f));
    return true;
}

bool test_suppressed_range_and_min_new_tokens()
{
    const Qwen3TTSGenerationConfig config = small_config();
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 100.0f, 90.0f, 80.0f};

    // Tokens 5 and 7 are always suppressed. EOS 6 is also suppressed until
    // two non-EOS main codes have been generated.
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {}, config) == 4);
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {4}, config) == 3);
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {4, 3}, config) == 6);
    return true;
}

bool test_repetition_penalty_can_change_argmax()
{
    Qwen3TTSGenerationConfig config = small_config();
    config.min_new_tokens = 0;
    std::vector<float> logits = {0.0f, 10.0f, 6.0f, 0.0f, 0.0f, -1.0f, -1.0f, -1.0f};
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {}, config) == 1);
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {1}, config) == 2);
    // Duplicate history entries still apply the penalty once, like the
    // gather/scatter implementation in Transformers.
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {1, 1}, config) == 2);
    return true;
}

bool test_tie_uses_lowest_token_and_nan_is_ignored()
{
    Qwen3TTSGenerationConfig config = small_config();
    config.min_new_tokens = 0;
    std::vector<float> logits = {
        std::numeric_limits<float>::quiet_NaN(), 7.0f, 7.0f, 1.0f,
        0.0f, -1.0f, -1.0f, -1.0f};
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {}, config) == 1);
    return true;
}

bool test_invalid_inputs_fail_closed()
{
    Qwen3TTSGenerationConfig config = small_config();
    std::vector<float> logits(8, 0.0f);
    CHECK(qwen3_tts_select_main_code_greedy(nullptr, logits.size(), {}, config) == -1);
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), 7, {}, config) == -1);
    config.repetition_penalty = 0.0f;
    CHECK(qwen3_tts_select_main_code_greedy(logits.data(), logits.size(), {}, config) == -1);
    return true;
}

bool test_pcm16_conversion_matches_libsndfile()
{
    CHECK(qwen3_tts_float_to_pcm16(0.0f) == 0);
    CHECK(qwen3_tts_float_to_pcm16(0.5f) == 16384);
    CHECK(qwen3_tts_float_to_pcm16(-0.5f) == -16384);
    CHECK(qwen3_tts_float_to_pcm16(0.00001f) == 0);
    CHECK(qwen3_tts_float_to_pcm16(-0.00001f) == -1);
    CHECK(qwen3_tts_float_to_pcm16(1.0f) == 32767);
    CHECK(qwen3_tts_float_to_pcm16(2.0f) == 32767);
    CHECK(qwen3_tts_float_to_pcm16(-1.0f) == -32768);
    CHECK(qwen3_tts_float_to_pcm16(-2.0f) == -32768);
    CHECK(qwen3_tts_float_to_pcm16(std::numeric_limits<float>::quiet_NaN()) == 0);
    return true;
}

bool test_positive_integer_parser_is_strict()
{
    int value = 0;
    CHECK(qwen3_tts_parse_positive_int("1", value) && value == 1);
    CHECK(qwen3_tts_parse_positive_int("2147483647", value) &&
          value == std::numeric_limits<int>::max());
    CHECK(!qwen3_tts_parse_positive_int(nullptr, value));
    CHECK(!qwen3_tts_parse_positive_int("", value));
    CHECK(!qwen3_tts_parse_positive_int("0", value));
    CHECK(!qwen3_tts_parse_positive_int("-1", value));
    CHECK(!qwen3_tts_parse_positive_int("1x", value));
    CHECK(!qwen3_tts_parse_positive_int(" 1", value));
    CHECK(!qwen3_tts_parse_positive_int("2147483648", value));
    return true;
}

bool test_decoder_chunk_boundary_299_300_301()
{
    constexpr int context = 25;
    constexpr int chunk = 325;
    CHECK(qwen3_tts_decoder_chunk_request_is_valid(324, context, 299, chunk));
    CHECK(qwen3_tts_decoder_chunk_request_is_valid(325, context, 300, chunk));
    CHECK(!qwen3_tts_decoder_chunk_request_is_valid(326, context, 301, chunk));
    CHECK(!qwen3_tts_decoder_chunk_request_is_valid(324, context, 300, chunk));
    CHECK(!qwen3_tts_decoder_chunk_request_is_valid(1, -1, 1, chunk));
    CHECK(!qwen3_tts_decoder_chunk_request_is_valid(1, 0, 0, chunk));
    CHECK(!qwen3_tts_decoder_chunk_request_is_valid(
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 1, chunk));
    return true;
}

bool test_runtime_buffer_validation_fails_closed()
{
    std::vector<int32_t> codes(2 * 16, 7);
    CHECK(qwen3_tts_codes_request_is_valid(codes.data(), codes.size(), 2, 16, 2048));
    CHECK(!qwen3_tts_codes_request_is_valid(nullptr, codes.size(), 2, 16, 2048));
    CHECK(!qwen3_tts_codes_request_is_valid(codes.data(), codes.size() - 1, 2, 16, 2048));
    CHECK(!qwen3_tts_codes_request_is_valid(codes.data(), codes.size(), -1, 16, 2048));
    codes[9] = -1;
    CHECK(!qwen3_tts_codes_request_is_valid(codes.data(), codes.size(), 2, 16, 2048));
    codes[9] = 2048;
    CHECK(!qwen3_tts_codes_request_is_valid(codes.data(), codes.size(), 2, 16, 2048));

    CHECK(qwen3_tts_hidden_request_is_valid(325u * 1024u, 325, 1024));
    CHECK(!qwen3_tts_hidden_request_is_valid(325u * 1024u - 1u, 325, 1024));
    CHECK(!qwen3_tts_hidden_request_is_valid(0, -1, 1024));
    CHECK(!qwen3_tts_hidden_request_is_valid(0, 1, 0));
    return true;
}

} // namespace

int main()
{
    const struct {
        const char* name;
        bool (*run)();
    } tests[] = {
        {"repetition_penalty_matches_transformers", test_repetition_penalty_matches_transformers},
        {"suppressed_range_and_min_new_tokens", test_suppressed_range_and_min_new_tokens},
        {"repetition_penalty_can_change_argmax", test_repetition_penalty_can_change_argmax},
        {"tie_uses_lowest_token_and_nan_is_ignored", test_tie_uses_lowest_token_and_nan_is_ignored},
        {"invalid_inputs_fail_closed", test_invalid_inputs_fail_closed},
        {"pcm16_conversion_matches_libsndfile", test_pcm16_conversion_matches_libsndfile},
        {"positive_integer_parser_is_strict", test_positive_integer_parser_is_strict},
        {"decoder_chunk_boundary_299_300_301", test_decoder_chunk_boundary_299_300_301},
        {"runtime_buffer_validation_fails_closed", test_runtime_buffer_validation_fails_closed},
    };

    int failed = 0;
    for (const auto& test : tests)
    {
        const bool passed = test.run();
        std::cout << test.name << ": " << (passed ? "PASSED" : "FAILED") << '\n';
        if (!passed) failed++;
    }
    return failed == 0 ? 0 : 1;
}
