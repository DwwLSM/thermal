#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/phase.hpp"
#include "thermal/secret_vault.hpp"
#include "thermal/tier.hpp"

namespace thermal {

struct EventRecord final {
    std::uint64_t seq{0};
    std::string ts;
    std::string run_id;
    std::string stream;  // "intent" or "execution"
    std::string type;
    std::string phase;
    std::string tier;
    nlohmann::json payload = nlohmann::json::object();

    nlohmann::json to_json() const;
    static EventRecord from_json(const nlohmann::json& j);
};

struct RunTelemetry final {
    std::string run_id;
    std::uint64_t event_count{0};
    std::uint64_t tokens_in{0};
    std::uint64_t tokens_out{0};
    int iterations{0};
    std::string tier{"L1"};
    int rejections{0};
    int escalations{0};
    std::string halt_reason;
    int exit_code{-1};
    std::int64_t total_latency_ms{0};
    std::string final_phase{"Idle"};

    nlohmann::json to_json() const;
    static RunTelemetry derive_from_events(const std::vector<EventRecord>& events);
    static RunTelemetry derive_from_jsonl(const std::filesystem::path& path);
};

class JsonlEventLog final {
public:
    JsonlEventLog(std::filesystem::path file_path, std::string run_id);

    void set_redactor(std::shared_ptr<SecretRedactor> redactor);

    EventRecord append(
        const std::string& stream,
        const std::string& type,
        PhaseKind phase,
        std::optional<TierKind> tier,
        nlohmann::json payload = nlohmann::json::object());

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_path_; }
    [[nodiscard]] const std::string& run_id() const noexcept { return run_id_; }

    static std::vector<EventRecord> read_all(const std::filesystem::path& path);

private:
    std::filesystem::path file_path_;
    std::string run_id_;
    std::uint64_t next_seq_{1};
    std::shared_ptr<SecretRedactor> redactor_;
    std::mutex mu_;
};

}  // namespace thermal
