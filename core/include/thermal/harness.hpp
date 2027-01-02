#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "thermal/circuit_breaker.hpp"
#include "thermal/config.hpp"
#include "thermal/git_manager.hpp"
#include "thermal/intent_audit.hpp"
#include "thermal/jsonl_log.hpp"
#include "thermal/openai_client.hpp"
#include "thermal/phase.hpp"
#include "thermal/prefilter.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tools.hpp"

namespace thermal {

enum class MockScenario {
    HappyPath,
    ConflictEscalateOnly,
    ConflictElevateToL2,
    PlanRejectionOverrun,
};

struct HarnessRunOptions final {
    std::string run_id;
    std::filesystem::path proposal_path;
    bool mock_mode{false};
    MockScenario mock_scenario{MockScenario::HappyPath};
    bool auto_elevate_to_l2{false};
    bool rollback_on_halt{true};
    bool require_manual_plan_approval{false};
};

struct HarnessRunResult final {
    std::string run_id;
    PhaseKind final_phase{PhaseKind::Idle};
    int exit_code{1};
    std::filesystem::path jsonl_log_path;
    std::filesystem::path diff_artifact_path;
    std::optional<EscalationReport> escalation;
    std::optional<DeliveryReport> delivery_report;
    RunTelemetry telemetry{};
    std::string summary;

    nlohmann::json to_json() const;
};

class HarnessEngine final {
public:
    HarnessEngine(RunConfig config, ILlmClient& llm_client, ICommandRunner& command_runner);

    [[nodiscard]] HarnessRunResult run(const HarnessRunOptions& options);

    // Deterministic mock LLM client used for reproducible closed-loop demos & tests.
    static std::unique_ptr<ILlmClient> make_mock_client(MockScenario scenario);

private:
    RunConfig config_;
    ILlmClient& llm_client_;
    ICommandRunner& command_runner_;
};

}  // namespace thermal
