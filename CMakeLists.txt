cmake_minimum_required(VERSION 3.24)

project(thermal VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optional ccache launcher
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    message(STATUS "Thermal: using ccache at ${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# OpenSSL (mandatory from M0 for HTTPS via cpp-httplib)
if(MINGW AND NOT DEFINED OPENSSL_ROOT_DIR AND EXISTS "C:/msys64/ucrt64/include/openssl/ssl.h")
    set(OPENSSL_ROOT_DIR "C:/msys64/ucrt64")
endif()
find_package(OpenSSL REQUIRED)

# nlohmann/json (prefer installed package, then vendored single-header, else FetchContent)
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann/json.hpp")
        add_library(thermal_nlohmann_json INTERFACE)
        target_include_directories(thermal_nlohmann_json SYSTEM INTERFACE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
        )
        add_library(nlohmann_json::nlohmann_json ALIAS thermal_nlohmann_json)
    else()
        include(FetchContent)
        FetchContent_Declare(
            nlohmann_json
            URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()
endif()

# cpp-httplib (prefer vendored single-header in third_party/httplib, else find_package)
add_library(thermal_httplib INTERFACE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib/httplib.h")
    target_include_directories(thermal_httplib SYSTEM INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib"
    )
else()
    find_package(httplib REQUIRED)
    target_link_libraries(thermal_httplib INTERFACE httplib::httplib)
endif()
target_compile_definitions(thermal_httplib INTERFACE CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(thermal_httplib INTERFACE OpenSSL::SSL OpenSSL::Crypto)
if(WIN32)
    target_compile_definitions(thermal_httplib INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _WIN32_WINNT=0x0A00
    )
    target_link_libraries(thermal_httplib INTERFACE ws2_32 crypt32 advapi32 shell32 ole32 uuid)
elseif(APPLE)
    target_compile_definitions(thermal_httplib INTERFACE CPPHTTPLIB_USE_CERTS_FROM_MACOSX_KEYCHAIN)
    target_link_libraries(thermal_httplib INTERFACE "-framework CoreFoundation" "-framework Security")
endif()

# Shared strict compiler options interface
add_library(thermal_warnings INTERFACE)
if(MSVC)
    target_compile_options(thermal_warnings INTERFACE
        /utf-8
        /permissive-
        /Zc:__cplusplus
        /Zc:preprocessor
        /W4
    )
    target_compile_definitions(thermal_warnings INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
else()
    target_compile_options(thermal_warnings INTERFACE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# Core library
add_library(thermal_core STATIC
    core/src/bench.cpp
    core/src/circuit_breaker.cpp
    core/src/config.cpp
    core/src/git_manager.cpp
    core/src/harness.cpp
    core/src/http_server.cpp
    core/src/intent_audit.cpp
    core/src/intent_template.cpp
    core/src/jsonl_log.cpp
    core/src/openai_client.cpp
    core/src/prefilter.cpp
    core/src/sandbox.cpp
    core/src/secret_vault.cpp
    core/src/tools.cpp
    core/src/user_settings.cpp
)

target_include_directories(thermal_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)

target_link_libraries(thermal_core
    PUBLIC
        nlohmann_json::nlohmann_json
        thermal_httplib
    PRIVATE
        thermal_warnings
)

# CLI executable
add_executable(thermal
    core/src/main.cpp
)

target_link_libraries(thermal
    PRIVATE
        thermal_core
        thermal_warnings
)

# Tests
include(CTest)
if(BUILD_TESTING)
    # Keep assert() active in test binaries even during Release CI builds.
    add_library(thermal_test_opts INTERFACE)
    if(MSVC)
        target_compile_options(thermal_test_opts INTERFACE /UNDEBUG)
    else()
        target_compile_options(thermal_test_opts INTERFACE -UNDEBUG)
    endif()

    add_executable(test_type_state tests/test_type_state.cpp)
    target_link_libraries(test_type_state PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME type_state_compile_and_runtime COMMAND test_type_state)

    add_executable(test_openai_compat tests/test_openai_compat.cpp)
    target_link_libraries(test_openai_compat PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME openai_compat COMMAND test_openai_compat)

    add_executable(test_jsonl_log tests/test_jsonl_log.cpp)
    target_link_libraries(test_jsonl_log PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME jsonl_log COMMAND test_jsonl_log)

    add_executable(test_tool_gates tests/test_tool_gates.cpp)
    target_link_libraries(test_tool_gates PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME tool_gates COMMAND test_tool_gates)

    add_executable(test_prefilter tests/test_prefilter.cpp)
    target_link_libraries(test_prefilter PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME prefilter COMMAND test_prefilter)

    add_executable(test_circuit_breaker tests/test_circuit_breaker.cpp)
    target_link_libraries(test_circuit_breaker PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME circuit_breaker COMMAND test_circuit_breaker)

    add_executable(test_git_rollback tests/test_git_rollback.cpp)
    target_link_libraries(test_git_rollback PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME git_rollback COMMAND test_git_rollback)

    add_executable(test_headless_e2e tests/test_headless_e2e.cpp)
    target_link_libraries(test_headless_e2e PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME headless_e2e COMMAND test_headless_e2e)

    add_executable(test_http_sse_bridge tests/test_http_sse_bridge.cpp)
    target_link_libraries(test_http_sse_bridge PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME http_sse_bridge COMMAND test_http_sse_bridge)

    add_executable(test_bench tests/test_bench.cpp)
    target_compile_definitions(test_bench PRIVATE THERMAL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_bench PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME bench_smoke COMMAND test_bench)

    add_executable(test_user_settings tests/test_user_settings.cpp)
    target_link_libraries(test_user_settings PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME user_settings COMMAND test_user_settings)

    add_executable(test_sandbox_security tests/test_sandbox_security.cpp)
    target_link_libraries(test_sandbox_security PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME sandbox_security COMMAND test_sandbox_security)

    add_executable(test_secret_vault tests/test_secret_vault.cpp)
    target_link_libraries(test_secret_vault PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME secret_vault COMMAND test_secret_vault)

    add_executable(test_intent_closed_loop tests/test_intent_closed_loop.cpp)
    target_link_libraries(test_intent_closed_loop PRIVATE thermal_core thermal_warnings thermal_test_opts)
    add_test(NAME intent_closed_loop COMMAND test_intent_closed_loop)
endif()
