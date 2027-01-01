#include "thermal/openai_client.hpp"

#include <chrono>
#include <cstdlib>
#include <regex>

#include <httplib.h>

namespace thermal {

namespace {

std::string get_env_string(const std::string& name) {
    if (name.empty()) {
        return {};
    }
    const char* val = std::getenv(name.c_str());
    return val ? std::string(val) : std::string{};
}

std::string trim_whitespace(std::string_view sv) {
    std::size_t start = 0;
    while (start < sv.size() && (sv[start] == ' ' || sv[start] == '\t' || sv[start] == '\r' || sv[start] == '\n')) {
        ++start;
    }
    std::size_t end = sv.size();
    while (end > start && (sv[end - 1] == ' ' || sv[end - 1] == '\t' || sv[end - 1] == '\r' || sv[end - 1] == '\n')) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

void extract_think_tags(std::string& content, std::string& reasoning) {
    const std::string open_tag = "<think>";
    const std::string close_tag = "</think>";
    std::size_t open_pos = content.find(open_tag);
    while (open_pos != std::string::npos) {
        const std::size_t close_pos = content.find(close_tag, open_pos + open_tag.size());
        if (close_pos == std::string::npos) {
            break;
        }
        const std::string segment = content.substr(
            open_pos + open_tag.size(),
            close_pos - (open_pos + open_tag.size()));
        if (!reasoning.empty()) {
            reasoning += "\n";
        }
        reasoning += trim_whitespace(segment);
        content.erase(open_pos, (close_pos + close_tag.size()) - open_pos);
        open_pos = content.find(open_tag);
    }
    content = trim_whitespace(content);
}

}  // namespace

ParsedEndpointUrl OpenAiCompatClient::parse_url(const std::string& url) {
    ParsedEndpointUrl out{};
    std::string rest = url;
    if (rest.rfind("https://", 0) == 0) {
        out.use_ssl = true;
        out.port = 443;
        rest = rest.substr(8);
    } else if (rest.rfind("http://", 0) == 0) {
        out.use_ssl = false;
        out.port = 80;
        rest = rest.substr(7);
    } else {
        return out;
    }

    const std::size_t slash_pos = rest.find('/');
    std::string authority = slash_pos == std::string::npos ? rest : rest.substr(0, slash_pos);
    out.base_path = slash_pos == std::string::npos ? "" : rest.substr(slash_pos);
    while (!out.base_path.empty() && out.base_path.back() == '/') {
        out.base_path.pop_back();
    }

    const std::size_t colon_pos = authority.rfind(':');
    if (colon_pos != std::string::npos) {
        out.host = authority.substr(0, colon_pos);
        try {
            out.port = std::stoi(authority.substr(colon_pos + 1));
        } catch (...) {
            return ParsedEndpointUrl{};
        }
    } else {
        out.host = authority;
    }

    out.valid = !out.host.empty() && out.port > 0 && out.port <= 65535;
    return out;
}

nlohmann::json OpenAiCompatClient::build_request_body(
    const EndpointConfig& endpoint,
    const LlmRequest& request) {
    nlohmann::json msgs = nlohmann::json::array();
    for (const auto& m : request.messages) {
        std::string mapped_role = m.role;
        if (mapped_role == "developer" && !endpoint.compat.supports_developer_role) {
            mapped_role = "system";
        }
        nlohmann::json item{
            {"role", mapped_role},
            {"content", m.content},
        };
        if (!m.tool_call_id.empty()) {
            item["tool_call_id"] = m.tool_call_id;
        }
        if (!m.name.empty()) {
            item["name"] = m.name;
        }
        if (m.tool_calls.is_array() && !m.tool_calls.empty()) {
            item["tool_calls"] = m.tool_calls;
        }
        msgs.push_back(std::move(item));
    }

    const std::string max_tokens_key = endpoint.compat.max_tokens_field.empty()
        ? "max_tokens"
        : endpoint.compat.max_tokens_field;

    nlohmann::json body{
        {"model", endpoint.model},
        {"messages", std::move(msgs)},
        {"temperature", request.temperature},
        {max_tokens_key, request.max_tokens},
    };

    if (request.tools.is_array() && !request.tools.empty()) {
        body["tools"] = request.tools;
    }
    return body;
}

LlmResponse OpenAiCompatClient::parse_response_body(
    const EndpointConfig& endpoint,
    int http_status,
    const std::string& body,
    std::int64_t latency_ms) {
    LlmResponse out{};
    out.http_status = http_status;
    out.latency_ms = latency_ms;

    if (http_status < 200 || http_status >= 300) {
        out.ok = false;
        out.error = "HTTP " + std::to_string(http_status) + ": " + body;
        return out;
    }

    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(body);
    } catch (const std::exception& ex) {
        out.ok = false;
        out.error = std::string("Invalid JSON response: ") + ex.what();
        return out;
    }

    out.raw_response = parsed;

    if (parsed.contains("usage") && parsed["usage"].is_object()) {
        const auto& u = parsed["usage"];
        out.tokens_in = u.value("prompt_tokens", std::uint64_t{0});
        out.tokens_out = u.value("completion_tokens", std::uint64_t{0});
    }

    if (!parsed.contains("choices") || !parsed["choices"].is_array() || parsed["choices"].empty()) {
        out.ok = false;
        out.error = "Response missing non-empty choices array";
        return out;
    }

    const auto& choice = parsed["choices"][0];
    out.finish_reason = choice.value("finish_reason", std::string{});

    if (choice.contains("message") && choice["message"].is_object()) {
        const auto& msg = choice["message"];
        if (msg.contains("content") && msg["content"].is_string()) {
            out.content = msg["content"].get<std::string>();
        }
        if (endpoint.compat.thinking_format == "reasoning_content" &&
            msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
            out.reasoning_content = msg["reasoning_content"].get<std::string>();
        } else if (endpoint.compat.thinking_format == "think_tags") {
            extract_think_tags(out.content, out.reasoning_content);
        }

        if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
            for (const auto& tc : msg["tool_calls"]) {
                ToolCallRequest req{};
                req.id = tc.value("id", std::string{});
                if (tc.contains("function") && tc["function"].is_object()) {
                    const auto& fn = tc["function"];
                    req.name = fn.value("name", std::string{});
                    if (fn.contains("arguments")) {
                        if (fn["arguments"].is_string()) {
                            const auto raw_args = fn["arguments"].get<std::string>();
                            try {
                                req.arguments = raw_args.empty()
                                    ? nlohmann::json::object()
                                    : nlohmann::json::parse(raw_args);
                            } catch (...) {
                                out.ok = false;
                                out.error = "Malformed tool_call JSON arguments for " + req.name;
                                return out;
                            }
                        } else if (fn["arguments"].is_object()) {
                            req.arguments = fn["arguments"];
                        }
                    }
                }
                if (!req.name.empty()) {
                    out.tool_calls.push_back(std::move(req));
                }
            }
        }
    }

    out.ok = true;
    return out;
}

LlmResponse OpenAiCompatClient::chat_complete(
    const EndpointConfig& endpoint,
    const LlmRequest& request) {
    const auto started = std::chrono::steady_clock::now();
    const auto parsed_url = parse_url(endpoint.base_url);
    if (!parsed_url.valid) {
        LlmResponse err{};
        err.ok = false;
        err.error = "Invalid endpoint base_url: " + endpoint.base_url;
        return err;
    }

    const std::string path = parsed_url.base_path + "/chat/completions";
    const std::string payload = build_request_body(endpoint, request).dump();

    httplib::Headers headers{
        {"Accept", "application/json"},
    };
    const std::string api_key = !endpoint.api_key.empty()
        ? endpoint.api_key
        : get_env_string(endpoint.api_key_env);
    if (!api_key.empty()) {
        headers.emplace("Authorization", "Bearer " + api_key);
    }

    const int timeout_sec = std::max(1, endpoint.timeout_ms / 1000);
    httplib::Result res;
    if (parsed_url.use_ssl) {
        httplib::SSLClient cli(parsed_url.host, parsed_url.port);
        cli.set_connection_timeout(timeout_sec, 0);
        cli.set_read_timeout(timeout_sec, 0);
        cli.set_write_timeout(timeout_sec, 0);
        res = cli.Post(path, headers, payload, "application/json");
    } else {
        httplib::Client cli(parsed_url.host, parsed_url.port);
        cli.set_connection_timeout(timeout_sec, 0);
        cli.set_read_timeout(timeout_sec, 0);
        cli.set_write_timeout(timeout_sec, 0);
        res = cli.Post(path, headers, payload, "application/json");
    }

    const auto finished = std::chrono::steady_clock::now();
    const auto latency_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(finished - started).count();

    if (!res) {
        LlmResponse err{};
        err.ok = false;
        err.latency_ms = latency_ms;
        err.error = "HTTP transport error: " + httplib::to_string(res.error());
        return err;
    }

    return parse_response_body(endpoint, res->status, res->body, latency_ms);
}

}  // namespace thermal
