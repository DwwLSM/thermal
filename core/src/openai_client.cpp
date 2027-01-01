#include "thermal/openai_client.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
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

struct PartialToolCall {
    std::string id;
    std::string name;
    std::string arguments_raw;
};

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
        } else if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
            out.reasoning_content = msg["reasoning_content"].get<std::string>();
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

LlmResponse OpenAiCompatClient::chat_complete_stream(
    const EndpointConfig& endpoint,
    const LlmRequest& request,
    const StreamCallbacks& callbacks,
    const std::atomic<bool>* cancel_flag) {
    const auto started = std::chrono::steady_clock::now();
    const auto parsed_url = parse_url(endpoint.base_url);
    if (!parsed_url.valid) {
        LlmResponse err{};
        err.ok = false;
        err.error = "Invalid endpoint base_url: " + endpoint.base_url;
        return err;
    }

    const std::string path = parsed_url.base_path + "/chat/completions";
    nlohmann::json body = build_request_body(endpoint, request);
    body["stream"] = true;
    const std::string payload = body.dump();

    httplib::Headers headers{
        {"Accept", "text/event-stream, application/json"},
    };
    const std::string api_key = !endpoint.api_key.empty()
        ? endpoint.api_key
        : get_env_string(endpoint.api_key_env);
    if (!api_key.empty()) {
        headers.emplace("Authorization", "Bearer " + api_key);
    }

    int captured_status = 0;
    std::string captured_content_type;
    std::string raw_buffer;
    std::string line_buffer;
    bool is_sse = false;
    bool saw_sse_chunk = false;
    bool cancelled = false;

    LlmResponse out{};
    std::map<int, PartialToolCall> partial_tools;

    auto process_sse_line = [&](const std::string& raw_line) {
        std::string line = raw_line;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.rfind("data:", 0) != 0) {
            return;
        }
        std::string data = trim_whitespace(std::string_view(line).substr(5));
        if (data.empty() || data == "[DONE]") {
            return;
        }
        saw_sse_chunk = true;
        nlohmann::json chunk;
        try {
            chunk = nlohmann::json::parse(data);
        } catch (...) {
            return;
        }
        if (chunk.contains("usage") && chunk["usage"].is_object()) {
            const auto& u = chunk["usage"];
            out.tokens_in = u.value("prompt_tokens", out.tokens_in);
            out.tokens_out = u.value("completion_tokens", out.tokens_out);
        }
        if (!chunk.contains("choices") || !chunk["choices"].is_array() || chunk["choices"].empty()) {
            return;
        }
        const auto& choice = chunk["choices"][0];
        if (choice.contains("finish_reason") && choice["finish_reason"].is_string()) {
            out.finish_reason = choice["finish_reason"].get<std::string>();
        }
        if (!choice.contains("delta") || !choice["delta"].is_object()) {
            return;
        }
        const auto& delta = choice["delta"];
        if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
            const auto r = delta["reasoning_content"].get<std::string>();
            if (!r.empty()) {
                out.reasoning_content += r;
                if (callbacks.on_reasoning_delta) callbacks.on_reasoning_delta(r);
            }
        }
        if (delta.contains("content") && delta["content"].is_string()) {
            const auto c = delta["content"].get<std::string>();
            if (!c.empty()) {
                out.content += c;
                if (callbacks.on_content_delta) callbacks.on_content_delta(c);
            }
        }
        if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
            for (const auto& tc : delta["tool_calls"]) {
                const int idx = tc.value("index", 0);
                auto& entry = partial_tools[idx];
                if (tc.contains("id") && tc["id"].is_string() && !tc["id"].get<std::string>().empty()) {
                    entry.id = tc["id"].get<std::string>();
                }
                if (tc.contains("function") && tc["function"].is_object()) {
                    const auto& fn = tc["function"];
                    if (fn.contains("name") && fn["name"].is_string() && !fn["name"].get<std::string>().empty()) {
                        entry.name += fn["name"].get<std::string>();
                    }
                    if (fn.contains("arguments") && fn["arguments"].is_string()) {
                        entry.arguments_raw += fn["arguments"].get<std::string>();
                    }
                }
            }
        }
    };

    httplib::ResponseHandler resp_handler = [&](const httplib::Response& resp) {
        captured_status = resp.status;
        captured_content_type = resp.get_header_value("Content-Type");
        is_sse = captured_content_type.find("text/event-stream") != std::string::npos;
        return true;
    };

    httplib::ContentReceiver content_receiver = [&](const char* data, std::size_t len) {
        if (cancel_flag && cancel_flag->load()) {
            cancelled = true;
            return false;
        }
        if (!is_sse && captured_status >= 200 && captured_status < 300) {
            // Some servers omit text/event-stream header even when sending SSE; sniff first chunk.
            if (raw_buffer.empty() && len >= 5 && std::string_view(data, len).find("data:") != std::string_view::npos) {
                is_sse = true;
            }
        }
        if (is_sse && captured_status >= 200 && captured_status < 300) {
            line_buffer.append(data, len);
            std::size_t nl = std::string::npos;
            while ((nl = line_buffer.find('\n')) != std::string::npos) {
                std::string line = line_buffer.substr(0, nl);
                line_buffer.erase(0, nl + 1);
                process_sse_line(line);
            }
        } else {
            raw_buffer.append(data, len);
        }
        return true;
    };

    const int timeout_sec = std::max(1, endpoint.timeout_ms / 1000);
    httplib::Result res;
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = path;
    hreq.headers = headers;
    hreq.set_header("Content-Type", "application/json");
    hreq.body = payload;
    hreq.response_handler = resp_handler;
    hreq.content_receiver = [&](const char* data, std::size_t len, std::uint64_t, std::uint64_t) {
        return content_receiver(data, len);
    };

    if (parsed_url.use_ssl) {
        httplib::SSLClient cli(parsed_url.host, parsed_url.port);
        cli.set_connection_timeout(timeout_sec, 0);
        cli.set_read_timeout(timeout_sec, 0);
        cli.set_write_timeout(timeout_sec, 0);
        res = cli.send(hreq);
    } else {
        httplib::Client cli(parsed_url.host, parsed_url.port);
        cli.set_connection_timeout(timeout_sec, 0);
        cli.set_read_timeout(timeout_sec, 0);
        cli.set_write_timeout(timeout_sec, 0);
        res = cli.send(hreq);
    }

    const auto finished = std::chrono::steady_clock::now();
    const auto latency_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(finished - started).count();

    if (cancelled) {
        out.ok = false;
        out.http_status = captured_status;
        out.latency_ms = latency_ms;
        out.error = "Cancelled by user";
        return out;
    }

    if (!res && !saw_sse_chunk) {
        out.ok = false;
        out.latency_ms = latency_ms;
        out.error = "HTTP transport error: " + httplib::to_string(res.error());
        return out;
    }

    if (!line_buffer.empty() && is_sse) {
        process_sse_line(line_buffer);
    }

    if (!saw_sse_chunk) {
        const int status = captured_status != 0 ? captured_status : (res ? res->status : 0);
        const std::string& body_str = !raw_buffer.empty() ? raw_buffer : (res ? res->body : std::string{});
        auto parsed = parse_response_body(endpoint, status, body_str, latency_ms);
        if (parsed.ok) {
            if (!parsed.reasoning_content.empty() && callbacks.on_reasoning_delta) {
                callbacks.on_reasoning_delta(parsed.reasoning_content);
            }
            if (!parsed.content.empty() && callbacks.on_content_delta) {
                callbacks.on_content_delta(parsed.content);
            }
        }
        return parsed;
    }

    out.http_status = captured_status;
    out.latency_ms = latency_ms;
    if (captured_status < 200 || captured_status >= 300) {
        out.ok = false;
        out.error = "HTTP " + std::to_string(captured_status) + ": " + raw_buffer;
        return out;
    }

    if (endpoint.compat.thinking_format == "think_tags") {
        extract_think_tags(out.content, out.reasoning_content);
    }

    for (auto& [idx, pt] : partial_tools) {
        (void)idx;
        if (pt.name.empty()) continue;
        ToolCallRequest tc{};
        tc.id = pt.id.empty() ? ("call_" + std::to_string(out.tool_calls.size() + 1)) : pt.id;
        tc.name = pt.name;
        if (!pt.arguments_raw.empty()) {
            try {
                tc.arguments = nlohmann::json::parse(pt.arguments_raw);
            } catch (...) {
                out.ok = false;
                out.error = "Malformed streamed tool_call JSON arguments for " + pt.name;
                return out;
            }
        }
        out.tool_calls.push_back(std::move(tc));
    }

    out.ok = true;
    return out;
}

}  // namespace thermal
