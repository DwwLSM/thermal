#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/harness.hpp"
#include "thermal/jsonl_log.hpp"

namespace thermal {

struct BenchTaskSpec final {
    std::string id;
    std::string title;
    std::string scenario;  // "happy_path" or "premise_conflict"
    std::string proposal_md;
};

struct BenchArmSummary final {
    std::string arm;  // "l1_only" or "l1_l2_escalate"
    int tasks_total{0};
    int tasks_passed{0};
    double pass_rate{0.0};
    std::uint64_t total_tokens_in{0};
    std::uint64_t total_tokens_out{0};
    int total_iterations{0};
    int total_rejections{0};
    int total_escalations{0};
    int total_halts{0};
    std::int64_t total_latency_ms{0};

    nlohmann::json to_json() const;
};

struct BenchTaskOutcome final {
    std::string task_id;
    std::string arm;
    std::string final_phase;
    int exit_code{1};
    std::string jsonl_log_path;
    RunTelemetry telemetry{};

    nlohmann::json to_json() const;
};

struct BenchSuiteReport final {
    std::string suite_name;
    int task_count{0};
    BenchArmSummary l1_only{};
    BenchArmSummary l1_l2_escalate{};
    std::vector<BenchTaskOutcome> outcomes;

    nlohmann::json to_json() const;
};

class BenchmarkRunner final {
public:
    explicit BenchmarkRunner(std::filesystem::path runs_dir = "runs");

    [[nodiscard]] static std::pair<std::string, std::vector<BenchTaskSpec>> load_suite(
        const std::filesystem::path& suite_path);

    [[nodiscard]] BenchSuiteReport run_suite(const std::filesystem::path& suite_path) const;

private:
    std::filesystem::path runs_dir_;
};

}  // namespace thermal
