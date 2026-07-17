cmake_minimum_required(VERSION 3.21)

project(ncnn_llm VERSION 0.1.0 LANGUAGES C CXX)

option(NCNN_LLM_BUILD_EXAMPLES "Build command-line examples" ON)
option(NCNN_LLM_BUILD_TESTS "Build model-independent tests" ON)
option(NCNN_LLM_FETCH_DEPS "Fetch ncnn and nlohmann_json when packages are unavailable" OFF)
option(NCNN_LLM_ENABLE_VULKAN "Enable Vulkan in an in-tree or fetched ncnn build" OFF)
option(NCNN_LLM_STRICT_PARITY "Build the deterministic cross-platform parity profile" OFF)
option(NCNN_LLM_REQUIRE_MODEL_TESTS "Fail configure unless Qwen3-TTS model tests can be registered" OFF)
set(NCNN_SOURCE_DIR "" CACHE PATH "Path to an ncnn source checkout")
set(NLOHMANN_JSON_SOURCE_DIR "" CACHE PATH "Path to a nlohmann/json source checkout")
set(QWEN3_TTS_MODEL_DIR "" CACHE PATH "Path to a verified converted Qwen3-TTS model package")
set(QWEN3_TTS_ASSET_MANIFEST
    "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3-tts/conversion-assets-cpu.json"
    CACHE FILEPATH "SHA-256 manifest matching QWEN3_TTS_MODEL_DIR")
set(QWEN3_TTS_E2E_TIMEOUT 300 CACHE STRING
    "Timeout in seconds for the Qwen3-TTS real-model smoke test")
set(NCNN_LLM_EXPECTED_SYSTEM_PROCESSOR "" CACHE STRING
    "Regex that CMAKE_SYSTEM_PROCESSOR must match for a platform-specific preset")
set(NCNN_GIT_TAG "13b6d5318c73be53bb386fa51e8067615d0eb7c1" CACHE STRING
    "Pinned ncnn revision used by FetchContent")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NCNN_LLM_EXPECTED_SYSTEM_PROCESSOR AND
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "${NCNN_LLM_EXPECTED_SYSTEM_PROCESSOR}")
    message(FATAL_ERROR
        "CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}' does not match "
        "the selected preset requirement '${NCNN_LLM_EXPECTED_SYSTEM_PROCESSOR}'.")
endif()

if(NCNN_LLM_STRICT_PARITY)
    if(CMAKE_BUILD_TYPE MATCHES "^(Release|RELEASE|release)$")
        message(FATAL_ERROR
            "NCNN_LLM_STRICT_PARITY cannot use CMAKE_BUILD_TYPE=Release because "
            "the pinned ncnn release build enables fast-math. Use RelWithDebInfo.")
    endif()
    if(NOT CMAKE_EXPORT_COMPILE_COMMANDS)
        message(FATAL_ERROR
            "NCNN_LLM_STRICT_PARITY requires CMAKE_EXPORT_COMPILE_COMMANDS=ON "
            "so compiler flags can be audited.")
    endif()
    if(NOT NCNN_SOURCE_DIR AND NOT NCNN_LLM_FETCH_DEPS)
        message(FATAL_ERROR
            "NCNN_LLM_STRICT_PARITY requires NCNN_SOURCE_DIR or "
            "NCNN_LLM_FETCH_DEPS=ON; a prebuilt ncnn package cannot prove its flags.")
    endif()
    set(NCNN_OPENMP OFF CACHE BOOL "Disable OpenMP in the strict parity profile" FORCE)
endif()

if(MSVC)
    add_compile_options(/utf-8)
    add_compile_definitions(NOMINMAX)
endif()

function(ncnn_llm_configure_ncnn)
    set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(NCNN_VULKAN ${NCNN_LLM_ENABLE_VULKAN} CACHE BOOL "" FORCE)
endfunction()

if(NCNN_SOURCE_DIR)
    ncnn_llm_configure_ncnn()
    add_subdirectory("${NCNN_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/ncnn")
else()
    find_package(ncnn CONFIG QUIET)
endif()

if(NLOHMANN_JSON_SOURCE_DIR)
    add_subdirectory("${NLOHMANN_JSON_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/nlohmann_json" EXCLUDE_FROM_ALL)
else()
    find_package(nlohmann_json CONFIG QUIET)
endif()

if(NCNN_LLM_FETCH_DEPS AND (NOT TARGET ncnn OR NOT TARGET nlohmann_json::nlohmann_json))
    include(FetchContent)

    if(NOT TARGET ncnn)
        ncnn_llm_configure_ncnn()
        FetchContent_Declare(
            ncnn
            GIT_REPOSITORY https://github.com/Tencent/ncnn.git
            GIT_TAG ${NCNN_GIT_TAG}
            GIT_SHALLOW FALSE
        )
        FetchContent_MakeAvailable(ncnn)
    endif()

    if(NOT TARGET nlohmann_json::nlohmann_json)
        FetchContent_Declare(
            nlohmann_json
            URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
            URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()
endif()

if(NOT TARGET ncnn)
    message(FATAL_ERROR
        "ncnn was not found. Set NCNN_SOURCE_DIR, install ncnn's CMake package, "
        "or configure with -DNCNN_LLM_FETCH_DEPS=ON.")
endif()

if(NCNN_SOURCE_DIR)
    set(NCNN_LLM_NCNN_SOURCE_ROOT "${NCNN_SOURCE_DIR}")
    set(NCNN_LLM_NCNN_BINARY_ROOT "${CMAKE_BINARY_DIR}/ncnn")
elseif(DEFINED ncnn_SOURCE_DIR AND ncnn_SOURCE_DIR)
    set(NCNN_LLM_NCNN_SOURCE_ROOT "${ncnn_SOURCE_DIR}")
    set(NCNN_LLM_NCNN_BINARY_ROOT "${ncnn_BINARY_DIR}")
endif()

if(NCNN_LLM_STRICT_PARITY)
    if(NOT IS_DIRECTORY "${NCNN_LLM_NCNN_SOURCE_ROOT}")
        message(FATAL_ERROR
            "NCNN_LLM_STRICT_PARITY could not identify the ncnn source root for "
            "the compile-flag audit.")
    endif()
    if(NOT IS_DIRECTORY "${NCNN_LLM_NCNN_BINARY_ROOT}")
        message(FATAL_ERROR
            "NCNN_LLM_STRICT_PARITY could not identify the ncnn binary root for "
            "the compile-flag audit.")
    endif()
endif()

if(NOT TARGET nlohmann_json::nlohmann_json)
    message(FATAL_ERROR
        "nlohmann_json was not found. Set NLOHMANN_JSON_SOURCE_DIR, install its "
        "CMake package, or configure with -DNCNN_LLM_FETCH_DEPS=ON.")
endif()

add_library(ncnn_tokenizer STATIC
    src/utils/tokenizer/bpe_tokenizer.cpp
    src/utils/tokenizer/qwen_bpe.cpp
    src/utils/tokenizer/unigram_tokenizer.cpp
)
target_include_directories(ncnn_tokenizer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

add_library(ncnn_llm STATIC
    src/ncnn_embedding.cpp
    src/ncnn_llm_asr.cpp
    src/ncnn_llm_gpt.cpp
    src/ncnn_llm_ocr.cpp
    src/ncnn_text_runtime.cpp
    src/nllb_600m.cpp
    src/sampling.cpp
    src/tts/qwen3_tts_generation.cpp
    src/tts/qwen3_tts_frontend.cpp
    src/tts/qwen3_tts_runtime.cpp
    src/utils/gdr.cpp
    src/utils/image_utils.cpp
    src/utils/prompt.cpp
    src/utils/rope_embed.cpp
    src/utils/vision_rope.cpp
)
target_include_directories(ncnn_llm PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ncnn_llm
    PUBLIC
        ncnn
        ncnn_tokenizer
        nlohmann_json::nlohmann_json
)
if(NCNN_LLM_STRICT_PARITY)
    target_compile_definitions(ncnn_llm PUBLIC NCNN_LLM_STRICT_PARITY=1)
endif()

if(NCNN_LLM_BUILD_EXAMPLES)
    add_executable(llm_ncnn_run
        examples/llm_ncnn_run/cli_runner.cpp
        examples/llm_ncnn_run/json_utils.cpp
        examples/llm_ncnn_run/main.cpp
        examples/llm_ncnn_run/options.cpp
        examples/llm_ncnn_run/tools.cpp
        examples/llm_ncnn_run/util.cpp
    )
    target_include_directories(llm_ncnn_run PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_link_libraries(llm_ncnn_run PRIVATE ncnn_llm)

    add_executable(ocr_main examples/ocr_main.cpp)
    target_include_directories(ocr_main PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_link_libraries(ocr_main PRIVATE ncnn_llm)

    add_executable(asr_main examples/asr_main.cpp)
    target_include_directories(asr_main PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_link_libraries(asr_main PRIVATE ncnn_llm)

    add_executable(qwen3_tts_main examples/qwen3_tts_main.cpp)
    target_link_libraries(qwen3_tts_main PRIVATE ncnn_llm)

    add_executable(nllb_main examples/nllb_main.cpp)
    target_link_libraries(nllb_main PRIVATE ncnn_llm)

    add_executable(embedding_main examples/embedding_main.cpp)
    target_link_libraries(embedding_main PRIVATE ncnn_llm)

    add_executable(clip_main examples/clip_main.cpp)
    target_link_libraries(clip_main PRIVATE ncnn_llm)

    add_executable(bytelevelbpe_main examples/bytelevelbpe_main.cpp)
    target_link_libraries(bytelevelbpe_main PRIVATE ncnn_tokenizer)

    add_executable(unigram_main examples/unigram_main.cpp)
    target_link_libraries(unigram_main PRIVATE ncnn_tokenizer)

    if(WIN32)
        target_link_libraries(llm_ncnn_run PRIVATE shell32)
        target_link_libraries(ocr_main PRIVATE shell32)
        target_link_libraries(asr_main PRIVATE shell32)
        target_link_libraries(qwen3_tts_main PRIVATE shell32)
    endif()
endif()

include(GNUInstallDirs)
install(TARGETS ncnn_llm ncnn_tokenizer
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(NCNN_LLM_BUILD_EXAMPLES)
    install(TARGETS llm_ncnn_run ocr_main asr_main qwen3_tts_main nllb_main embedding_main clip_main
        bytelevelbpe_main unigram_main
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

if(NCNN_LLM_BUILD_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        if(NCNN_LLM_REQUIRE_MODEL_TESTS AND NOT NCNN_LLM_BUILD_EXAMPLES)
            message(FATAL_ERROR "NCNN_LLM_REQUIRE_MODEL_TESTS requires NCNN_LLM_BUILD_EXAMPLES=ON")
        endif()
        if(NCNN_LLM_REQUIRE_MODEL_TESTS AND NOT IS_DIRECTORY "${QWEN3_TTS_MODEL_DIR}")
            message(FATAL_ERROR
                "NCNN_LLM_REQUIRE_MODEL_TESTS requires QWEN3_TTS_MODEL_DIR to name "
                "an existing converted model directory.")
        endif()
        if(NCNN_LLM_REQUIRE_MODEL_TESTS AND
           (NOT EXISTS "${QWEN3_TTS_ASSET_MANIFEST}" OR
            IS_DIRECTORY "${QWEN3_TTS_ASSET_MANIFEST}"))
            message(FATAL_ERROR
                "NCNN_LLM_REQUIRE_MODEL_TESTS requires QWEN3_TTS_ASSET_MANIFEST to name "
                "a readable asset manifest; got '${QWEN3_TTS_ASSET_MANIFEST}'.")
        endif()

        add_executable(ncnn_llm_tests tests/test_llm.cpp)
        target_include_directories(ncnn_llm_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(ncnn_llm_tests PRIVATE ncnn_llm)
        add_test(NAME ncnn_llm_tests COMMAND ncnn_llm_tests)
        set_tests_properties(ncnn_llm_tests PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )

        add_executable(qwen3_tts_generation_tests
            tests/test_qwen3_tts_generation.cpp
            src/tts/qwen3_tts_generation.cpp
        )
        target_include_directories(qwen3_tts_generation_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        add_test(NAME qwen3_tts_generation_tests COMMAND qwen3_tts_generation_tests)

        if(NCNN_LLM_BUILD_EXAMPLES)
            add_test(NAME qwen3_tts_help COMMAND qwen3_tts_main --help)
        endif()

        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(NCNN_LLM_REQUIRE_MODEL_TESTS AND NOT Python3_Interpreter_FOUND)
            message(FATAL_ERROR "NCNN_LLM_REQUIRE_MODEL_TESTS requires a Python 3 interpreter")
        endif()
        if(Python3_Interpreter_FOUND)
            if(NCNN_LLM_BUILD_EXAMPLES)
                add_test(NAME qwen3_tts_rejects_invalid_frames
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/expect_failure.py"
                        --contains "invalid positive integer for --frames"
                        -- $<TARGET_FILE:qwen3_tts_main>
                        --model unused --frames 1x --out unused.wav)
                add_test(NAME qwen3_tts_rejects_invalid_threads
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/expect_failure.py"
                        --contains "invalid positive integer for --threads"
                        -- $<TARGET_FILE:qwen3_tts_main>
                        --model unused --frames 1 --threads bad --out unused.wav)
                add_test(NAME qwen3_tts_rejects_invalid_model_json
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/expect_failure.py"
                        --contains "root must be an object"
                        -- $<TARGET_FILE:qwen3_tts_main>
                        --model "${CMAKE_CURRENT_SOURCE_DIR}/tests/testdata/qwen3_tts_model_root_array.json"
                        --frames 1 --out unused.wav)
                set_tests_properties(
                    qwen3_tts_rejects_invalid_frames
                    qwen3_tts_rejects_invalid_threads
                    qwen3_tts_rejects_invalid_model_json
                    PROPERTIES LABELS "negative;qwen3-tts;regression"
                )
            endif()

            add_test(
                NAME ncnn_llm_tool_tests
                COMMAND "${Python3_EXECUTABLE}" -m unittest discover
                    -s "${CMAKE_CURRENT_SOURCE_DIR}/tests/python" -v
            )
            set_tests_properties(ncnn_llm_tool_tests PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            )

            if(NCNN_LLM_STRICT_PARITY)
                add_test(
                    NAME ncnn_llm_compile_flags
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/audit_compile_flags.py"
                        --compile-commands "${CMAKE_BINARY_DIR}/compile_commands.json"
                        --ncnn-source-root "${NCNN_LLM_NCNN_SOURCE_ROOT}"
                        --ncnn-binary-root "${NCNN_LLM_NCNN_BINARY_ROOT}"
                        --output "${CMAKE_BINARY_DIR}/test-output/compile-flags.json"
                )
                set_tests_properties(ncnn_llm_compile_flags PROPERTIES
                    LABELS "build;parity;regression"
                )
            endif()

            if(QWEN3_TTS_MODEL_DIR AND NCNN_LLM_BUILD_EXAMPLES)
                set(QWEN3_TTS_TEST_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-output/qwen3-tts")
                file(MAKE_DIRECTORY "${QWEN3_TTS_TEST_OUTPUT_DIR}")

                add_test(
                    NAME qwen3_tts_model_assets_verify
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/model_assets.py"
                        verify
                        --manifest "${QWEN3_TTS_ASSET_MANIFEST}"
                        --root "${QWEN3_TTS_MODEL_DIR}"
                )
                set_tests_properties(qwen3_tts_model_assets_verify PROPERTIES
                    LABELS "model;qwen3-tts;regression"
                    TIMEOUT 120
                )

                add_test(
                    NAME qwen3_tts_rejects_empty_text
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/expect_failure.py"
                        --contains "text input must not be empty"
                        -- $<TARGET_FILE:qwen3_tts_main>
                            --model "${QWEN3_TTS_MODEL_DIR}"
                            --frames 1
                            --text ""
                            --out "${QWEN3_TTS_TEST_OUTPUT_DIR}/must-not-exist.wav"
                )
                set_tests_properties(qwen3_tts_rejects_empty_text PROPERTIES
                    LABELS "negative;model;qwen3-tts;regression"
                    TIMEOUT 30
                )

                add_test(
                    NAME qwen3_tts_e2e_2f
                    COMMAND $<TARGET_FILE:qwen3_tts_main>
                        --model "${QWEN3_TTS_MODEL_DIR}"
                        --frames 2
                        --text-file "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3-tts/testdata/prompt.txt"
                        --speaker Ryan
                        --language English
                        --out "${QWEN3_TTS_TEST_OUTPUT_DIR}/ncnn-2f.wav"
                        --codes "${QWEN3_TTS_TEST_OUTPUT_DIR}/ncnn-2f-codes-i32.bin"
                        --threads 1
                        --no-vulkan
                )
                set_tests_properties(qwen3_tts_e2e_2f PROPERTIES
                    DEPENDS qwen3_tts_model_assets_verify
                    LABELS "model;qwen3-tts;e2e;regression"
                    PASS_REGULAR_EXPRESSION "generated frames=2"
                    TIMEOUT "${QWEN3_TTS_E2E_TIMEOUT}"
                    ENVIRONMENT
                        "QWEN3_TTS_PACKING=0;QWEN3_TTS_FP16=0;QWEN3_TTS_DECODER_THREADS=1;QWEN3_TTS_CODEPRED_CPU=1;QWEN3_TTS_CODEPRED_FP16=0;QWEN3_TTS_CODEPRED_FP16_MODE=0;MALLOC_ARENA_MAX=2"
                )

                add_test(
                    NAME qwen3_tts_parity_2f
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3-tts/compare.py"
                        --reference-codes "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3-tts/testdata/pytorch-exact-2f-codes-i32.bin"
                        --reference-wav "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3-tts/testdata/pytorch-exact-2f.wav"
                        --ncnn-codes "${QWEN3_TTS_TEST_OUTPUT_DIR}/ncnn-2f-codes-i32.bin"
                        --ncnn-wav "${QWEN3_TTS_TEST_OUTPUT_DIR}/ncnn-2f.wav"
                        --max-pcm-lsb 1
                        --output "${QWEN3_TTS_TEST_OUTPUT_DIR}/compare-pytorch-2f.json"
                )
                set_tests_properties(qwen3_tts_parity_2f PROPERTIES
                    DEPENDS qwen3_tts_e2e_2f
                    LABELS "model;qwen3-tts;parity;regression"
                    PASS_REGULAR_EXPRESSION "\"passed\": true"
                    TIMEOUT 60
                )
            endif()
        endif()
    endif()
endif()
