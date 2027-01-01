#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/openai_client.hpp"
#include "thermal/prompts.hpp"

using namespace thermal;

namespace {

int count_lines(std::string_view sv) {
    if (sv.empty()) return 0;
    int lines = 1;
    for (char c : sv) {
        if (c == '\n') ++lines;
    }
    return lines;
}

}  // namespace

int main() {
    // Verify ultra-short system prompts <= 8 lines
    assert(count_lines(kL1SystemPrompt) <= 8);
    assert(count_lines(kL2SystemPrompt) <= 8);

    // 1. URL parsing tests (HTTP & HTTPS)
    auto https_url = OpenAiCompatClient::parse_url("https://api.openai.com/v1/");
    assert(https_url.valid);
    assert(https_url.use_ssl);
    assert(https_url.host == "api.openai.com");
    assert(https_url.port == 443);
    assert(https_url.base_path == "/v1");

    auto local_url = OpenAiCompatClient::parse_url("http://127.0.0.1:8088/openai/v1");
    assert(local_url.valid);
    assert(!local_url.use_ssl);
    assert(local_url.host == "127.0.0.1");
    assert(local_url.port == 8088);
    assert(local_url.base_path == "/openai/v1");

    assert(!OpenAiCompatClient::parse_url("ftp://example.com").valid);

    // 2. Request compatibility mapping tests
    EndpointConfig ep_compat_false{};
    ep_compat_false.model = "deepseek-reasoner";
    ep_compat_false.compat.supports_developer_role = false;
    ep_compat_false.compat.max_tokens_field = "max_completion_tokens";
    ep_compat_false.compat.thinking_format = "reasoning_content";

    LlmRequest req{};
    req.messages = {
        ChatMessage{"developer", "Strict operational rules", "", "", nlohmann::json::array()},
        ChatMessage{"user", "Inspect repo", "", "", nlohmann::json::array()},
    };
    req.max_tokens = 1024;

    auto body = OpenAiCompatClient::build_request_body(ep_compat_false, req);
    assert(body["messages"][0]["role"] == "system");
    assert(body.contains("max_completion_tokens"));
    assert(body["max_completion_tokens"] == 1024);
    assert(!body.contains("max_tokens"));

    // 3. Think-tags parsing test
    EndpointConfig ep_think{};
    ep_think.compat.thinking_format = "think_tags";
    auto parsed_think = OpenAiCompatClient::parse_response_body(
        ep_think,
        200,
        R"({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "<think>checking files</think>\nFinal grounded answer."
                }
            }],
            "usage": {"prompt_tokens": 111, "completion_tokens": 29}
        })",
        42);
    assert(parsed_think.ok);
    assert(parsed_think.reasoning_content == "checking files");
    assert(parsed_think.content == "Final grounded answer.");
    assert(parsed_think.tokens_in == 111);
    assert(parsed_think.tokens_out == 29);

    // 4. Live local HTTP server round-trip with tool_calls & reasoning_content
    httplib::Server server;
    nlohmann::json captured_request;
    std::string captured_auth;

    server.Post("/v1/chat/completions", [&](const httplib::Request& r, httplib::Response& res) {
        captured_request = nlohmann::json::parse(r.body);
        captured_auth = r.get_header_value("Authorization");
        nlohmann::json reply{
            {"id", "chatcmpl-test-1"},
            {"choices",
             nlohmann::json::array({{
                 {"index", 0},
                 {"finish_reason", "tool_calls"},
                 {"message",
                  {
                      {"role", "assistant"},
                      {"content", ""},
                      {"reasoning_content", "Read file before editing"},
                      {"tool_calls",
                       nlohmann::json::array({{
                           {"id", "call_1"},
                           {"type", "function"},
                           {"function",
                            {
                                {"name", "read_file"},
                                {"arguments", R"({"path":"src/app.cpp"})"},
                            }},
                       }})},
                  }},
             }})},
            {"usage", {{"prompt_tokens", 250}, {"completion_tokens", 45}}},
        };
        res.set_content(reply.dump(), "application/json");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread server_thread([&]() { server.listen_after_bind(); });

#ifdef _WIN32
    _putenv_s("THERMAL_TEST_API_KEY", "sk-test-local-token");
#else
    setenv("THERMAL_TEST_API_KEY", "sk-test-local-token", 1);
#endif

    EndpointConfig live_ep = ep_compat_false;
    live_ep.base_url = "http://127.0.0.1:" + std::to_string(port) + "/v1";
    live_ep.api_key_env = "THERMAL_TEST_API_KEY";

    OpenAiCompatClient client;
    auto resp = client.chat_complete(live_ep, req);

    server.stop();
    server_thread.join();

    assert(resp.ok);
    assert(resp.http_status == 200);
    assert(captured_auth == "Bearer sk-test-local-token");
    assert(captured_request["messages"][0]["role"] == "system");
    assert(resp.reasoning_content == "Read file before editing");
    assert(resp.tool_calls.size() == 1);
    assert(resp.tool_calls[0].name == "read_file");
    assert(resp.tool_calls[0].arguments["path"] == "src/app.cpp");
    assert(resp.tokens_in == 250);
    assert(resp.tokens_out == 45);

    std::cout << "test_openai_compat PASSED\n";
    return 0;
}
