#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/git_manager.hpp"
#include "thermal/harness.hpp"
#include "thermal/intent_audit.hpp"
#include "thermal/jsonl_log.hpp"
#include "thermal/prefilter.hpp"

namespace thermal {

struct BridgeSessionState final {
    std::string run_id;
    PhaseKind phase{PhaseKind::Idle};
    TierKind tier{TierKind::L2};
    std::string proposal_md;
    std::string plan_md;
    std::filesystem::path jsonl_log_path;
    std::filesystem::path diff_artifact_path;
    std::optional<PreFilterResult> prefilter;
    std::optional<IntentAuditResult> intent_audit;
    std::optional<EscalationReport> escalation;
    GitSnapshot git_baseline{};
    int plan_rejections{0};
    bool conflict_demo{false};
    RunTelemetry telemetry{};

    nlohmann::json to_json() const;
};

// Local-only HTTP + SSE control bridge strictly bound to 127.0.0.1.
class ThermalHttpServer final {
public:
    ThermalHttpServer(RunConfig config, std::filesystem::path static_shell_dir = {});
    ~ThermalHttpServer();

    ThermalHttpServer(const ThermalHttpServer&) = delete;
    ThermalHttpServer& operator=(const ThermalHttpServer&) = delete;

    // Binds strictly to 127.0.0.1. Pass port = 0 for an ephemeral port. Returns bound port or -1.
    int start_async(int port = 7788);

    // Blocking server mode for CLI `thermal serve`.
    int serve_blocking(int port = 7788);

    void stop();
    [[nodiscard]] int bound_port() const noexcept { return bound_port_.load(); }
    [[nodiscard]] bool is_running() const noexcept { return running_.load(); }

private:
    void register_routes();
    void ensure_log_locked();
    void seed_demo_workspace_if_needed_locked();
    void refresh_telemetry_locked();

    nlohmann::json handle_push_proposal(const nlohmann::json& body);
    nlohmann::json handle_verify_plan(const nlohmann::json& body);
    nlohmann::json handle_approve_plan(const nlohmann::json& body);
    nlohmann::json handle_reject_plan(const nlohmann::json& body);
    nlohmann::json handle_escalate_l2(const nlohmann::json& body);
    nlohmann::json handle_rollback(const nlohmann::json& body);

    RunConfig config_;
    std::filesystem::path static_shell_dir_;
    httplib::Server server_;
    std::mutex state_mu_;
    BridgeSessionState session_{};
    std::unique_ptr<JsonlEventLog> active_log_;
    std::atomic<int> bound_port_{-1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread server_thread_;
};

}  // namespace thermal
