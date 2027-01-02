#include "thermal/jsonl_log.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace thermal {

namespace {

std::string utc_now_iso8601() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch()) %
                    1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setfill('0') << std::setw(3) << ms.count() << 'Z';
    return oss.str();
}

}  // namespace

nlohmann::json EventRecord::to_json() const {
    return nlohmann::json{
        {"seq", seq},
        {"ts", ts},
        {"run_id", run_id},
        {"stream", stream},
        {"type", type},
        {"phase", phase},
        {"tier", tier},
        {"payload", payload},
    };
}

EventRecord EventRecord::from_json(const nlohmann::json& j) {
    EventRecord rec{};
    rec.seq = j.value("seq", std::uint64_t{0});
    rec.ts = j.value("ts", std::string{});
    rec.run_id = j.value("run_id", std::string{});
    rec.stream = j.value("stream", std::string{"execution"});
    rec.type = j.value("type", std::string{});
    rec.phase = j.value("phase", std::string{});
    rec.tier = j.value("tier", std::string{});
    if (j.contains("payload")) {
        rec.payload = j["payload"];
    }
    return rec;
}

nlohmann::json RunTelemetry::to_json() const {
    return nlohmann::json{
        {"run_id", run_id},
        {"event_count", event_count},
        {"tokens_in", tokens_in},
        {"tokens_out", tokens_out},
        {"iterations", iterations},
        {"tier", tier},
        {"rejections", rejections},
        {"escalations", escalations},
        {"halt_reason", halt_reason},
        {"exit_code", exit_code},
        {"total_latency_ms", total_latency_ms},
        {"final_phase", final_phase},
    };
}

RunTelemetry RunTelemetry::derive_from_events(const std::vector<EventRecord>& events) {
    RunTelemetry t{};
    t.event_count = events.size();
    for (const auto& ev : events) {
        if (t.run_id.empty() && !ev.run_id.empty()) {
            t.run_id = ev.run_id;
        }
        if (!ev.tier.empty()) {
            t.tier = ev.tier;
        }
        if (!ev.phase.empty()) {
            t.final_phase = ev.phase;
        }

        if (ev.payload.is_object()) {
            if (ev.payload.contains("tokens_in") && ev.payload["tokens_in"].is_number_unsigned()) {
                t.tokens_in += ev.payload["tokens_in"].get<std::uint64_t>();
            }
            if (ev.payload.contains("tokens_out") && ev.payload["tokens_out"].is_number_unsigned()) {
                t.tokens_out += ev.payload["tokens_out"].get<std::uint64_t>();
            }
            if (ev.payload.contains("latency_ms") && ev.payload["latency_ms"].is_number_integer()) {
                t.total_latency_ms += ev.payload["latency_ms"].get<std::int64_t>();
            }
        }

        if (ev.type == "llm_turn") {
            ++t.iterations;
        } else if (ev.type == "prefilter_rejected" || ev.type == "intent_audit_rejected") {
            ++t.rejections;
        } else if (ev.type == "escalated") {
            ++t.escalations;
        } else if (ev.type == "circuit_breaker_halt") {
            if (ev.payload.is_object()) {
                t.halt_reason = ev.payload.value("reason", std::string{"halted"});
            } else {
                t.halt_reason = "halted";
            }
        } else if (ev.type == "verification_result" || ev.type == "run_finished") {
            if (ev.payload.is_object() && ev.payload.contains("exit_code") &&
                ev.payload["exit_code"].is_number_integer()) {
                t.exit_code = ev.payload["exit_code"].get<int>();
            }
        }
    }
    return t;
}

RunTelemetry RunTelemetry::derive_from_jsonl(const std::filesystem::path& path) {
    return derive_from_events(JsonlEventLog::read_all(path));
}

JsonlEventLog::JsonlEventLog(std::filesystem::path file_path, std::string run_id)
    : file_path_(std::move(file_path)), run_id_(std::move(run_id)) {
    if (file_path_.has_parent_path()) {
        std::filesystem::create_directories(file_path_.parent_path());
    }
    if (std::filesystem::exists(file_path_)) {
        const auto existing = read_all(file_path_);
        if (!existing.empty()) {
            next_seq_ = existing.back().seq + 1;
        }
    }
}

void JsonlEventLog::set_redactor(std::shared_ptr<SecretRedactor> redactor) {
    std::lock_guard<std::mutex> lock(mu_);
    redactor_ = std::move(redactor);
}

EventRecord JsonlEventLog::append(
    const std::string& stream,
    const std::string& type,
    PhaseKind phase,
    std::optional<TierKind> tier,
    nlohmann::json payload) {
    std::lock_guard<std::mutex> lock(mu_);

    if (redactor_ && !redactor_->empty()) {
        redactor_->redact_json(payload);
    }

    EventRecord rec{};
    rec.seq = next_seq_++;
    rec.ts = utc_now_iso8601();
    rec.run_id = run_id_;
    rec.stream = stream;
    rec.type = type;
    rec.phase = std::string(to_string(phase));
    rec.tier = tier.has_value() ? std::string(to_string(*tier)) : std::string{};
    rec.payload = std::move(payload);

    std::ofstream out(file_path_, std::ios::out | std::ios::app);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open JSONL log for append: " + file_path_.string());
    }
    out << rec.to_json().dump() << '\n';
    out.flush();
    return rec;
}

std::vector<EventRecord> JsonlEventLog::read_all(const std::filesystem::path& path) {
    std::vector<EventRecord> records;
    std::ifstream in(path);
    if (!in.is_open()) {
        return records;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        try {
            records.push_back(EventRecord::from_json(nlohmann::json::parse(line)));
        } catch (...) {
            // Ignore partially written trailing line during concurrent tailing.
        }
    }
    return records;
}

}  // namespace thermal
