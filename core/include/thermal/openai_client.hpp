#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"

namespace thermal {

struct ChatMessage final {
    std::string role;  // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string tool_call_id;
    std::string name;
    nlohmann::json tool_calls = nlohmann::json::array();
};

struct ToolCallRequest final {
    std::string id;
    std::string name;
    nlohmann::json arguments = nlohmann::json::object();
};

struct LlmRequest final {
    std::vector<ChatMessage> messages;
    nlohmann::json tools = nlohmann::json::array();
    int max_tokens = 2048;
    double temperature = 0.0;
};

struct LlmResponse final {
    bool ok{false};
    int http_status{0};
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCallRequest> tool_calls;
    std::uint64_t tokens_in{0};
    std::uint64_t tokens_out{0};
    std::int64_t latency_ms{0};
    std::string finish_reason;
    std::string error;
    nlohmann::json raw_response = nlohmann::json::object();
};

struct StreamCallbacks final {
    std::function<void(const std::string&)> on_content_delta;
    std::function<void(const std::string&)> on_reasoning_delta;
};

struct ParsedEndpointUrl final {
    bool valid{false};
    bool use_ssl{false};
    std::string host;
    int port{80};
    std::string base_path;
};

class ILlmClient {
public:
    virtual ~ILlmClient() = default;
    [[nodiscard]] virtual LlmResponse chat_complete(
        const EndpointConfig& endpoint,
        const LlmRequest& request) = 0;
};

class OpenAiCompatClient final : public ILlmClient {
public:
    [[nodiscard]] static ParsedEndpointUrl parse_url(const std::string& url);

    [[nodiscard]] static nlohmann::json build_request_body(
        const EndpointConfig& endpoint,
        const LlmRequest& request);

    [[nodiscard]] static LlmResponse parse_response_body(
        const EndpointConfig& endpoint,
        int http_status,
        const std::string& body,
        std::int64_t latency_ms);

    [[nodiscard]] LlmResponse chat_complete(
        const EndpointConfig& endpoint,
        const LlmRequest& request) override;

    // Streams chat completions via SSE (`stream: true`), invoking delta callbacks live.
    // Gracefully handles providers that return standard JSON instead of SSE.
    [[nodiscard]] LlmResponse chat_complete_stream(
        const EndpointConfig& endpoint,
        const LlmRequest& request,
        const StreamCallbacks& callbacks,
        const std::atomic<bool>* cancel_flag = nullptr);
};

}  // namespace thermal
