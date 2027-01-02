#pragma once

#include <atomic>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/git_manager.hpp"
#include "thermal/harness.hpp"
#include "thermal/intent_audit.hpp"
#include "thermal/intent_template.hpp"
#include "thermal/jsonl_log.hpp"
#include "thermal/openai_client.hpp"
#include "thermal/prefilter.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/secret_vault.hpp"
#include "thermal/user_settings.hpp"

namespace thermal {

struct WorkspaceInfo final {
    std::string path;
    bool exists{false};
    bool is_git_repo{false};
    bool is_clean{false};
    std::string branch;

    nlohmann::json to_json() const;
};

struct IntentChatMessage final {
    std::string role;  // "user" or "assistant"
    std::string content;
    std::string reasoning;
    std::string ts;

    nlohmann::json to_json() const;
};

struct SessionSummary final {
    std::string id;
    std::string title;
    std::string workspace_path;
    std::string updated_at;
    std::string phase{"Idle"};
    std::string tier{"L2"};
    int message_count{0};
    std::uint64_t event_count{0};

    nlohmann::json to_json() const;
};

struct EphemeralStreamFrame final {
    std::uint64_t id{0};
    std::string run_id;
    std::string type;
    nlohmann::json data;
};

struct BridgeSessionState final {
    std::string run_id;
    std::string title{"New Session"};
    PhaseKind phase{PhaseKind::Idle};
    TierKind tier{TierKind::L2};
    bool busy{false};
    std::string status_message;
    std::string proposal_md;
    std::string plan_md;
    std::string active_runtime{"none"};
    std::string diff_preview;
    std::filesystem::path jsonl_log_path;
    std::filesystem::path diff_artifact_path;
    std::optional<PreFilterResult> prefilter;
    std::optional<IntentAuditResult> intent_audit;
    std::optional<EscalationReport> escalation;
    std::optional<DeliveryReport> delivery_report;
    GitSnapshot git_baseline{};
    int plan_rejections{0};
    bool conflict_demo{false};
    bool mock_mode{false};
    WorkspaceInfo workspace{};
    std::vector<IntentChatMessage> intent_messages;
    RunTelemetry telemetry{};

    nlohmann::json to_json() const;
};

// Local-only HTTP + SSE control bridge strictly bound to 127.0.0.1.
class ThermalHttpServer final {
public:
    ThermalHttpServer(
        RunConfig config,
        std::filesystem::path static_shell_dir = {},
        std::filesystem::path user_config_path = UserSettings::default_config_path());
    ~ThermalHttpServer();

    ThermalHttpServer(const ThermalHttpServer&) = delete;
    ThermalHttpServer& operator=(const ThermalHttpServer&) = delete;

    // Binds strictly to 127.0.0.1. Pass port = 0 for an ephemeral port. Returns bound port or -1.
    int start_async(int port = 7788);

    // Blocking server mode: binds first free port in [start_port, end_port] on 127.0.0.1,
    // invokes on_bound(actual_port) right before listen_after_bind(), and blocks until stopped.
    int serve_blocking_range(
        int start_port = 7788,
        int end_port = 7798,
        std::function<void(int)> on_bound = nullptr);

    int serve_blocking(int port = 7788) { return serve_blocking_range(port, port, nullptr); }

    void stop();
    [[nodiscard]] int bound_port() const noexcept { return bound_port_.load(); }
    [[nodiscard]] bool is_running() const noexcept { return running_.load(); }

private:
    void register_routes();
    std::filesystem::path runs_root_locked() const;
    void ensure_log_locked();
    void sync_log_redactor_locked();
    void seed_demo_workspace_if_needed_locked();
    void refresh_telemetry_locked();
    void refresh_workspace_info_locked();
    void join_worker_if_finished();
    void launch_or_run(bool async, std::function<void()> task);
    void push_stream_delta(const std::string& run_id, const std::string& type, nlohmann::json payload);

    WorkspaceInfo inspect_workspace(const std::filesystem::path& dir) const;
    std::string summarize_workspace_files(const std::filesystem::path& dir) const;
    std::string capture_git_diff_preview(const std::filesystem::path& dir) const;
    std::vector<std::string> capture_git_status_lines(const std::filesystem::path& dir) const;
    std::vector<SessionSummary> list_sessions_locked() const;

    // Real & mock phase runners (execute without holding state_mu_ during network/tool I/O).
    void run_intent_chat_turn(
        std::string run_id,
        std::string user_msg,
        bool generate_proposal,
        std::string tier_override);
    void run_planning_and_verification(
        std::string run_id,
        std::string proposal_md,
        std::string explicit_plan_md,
        bool conflict_demo,
        bool mock_mode);
    void run_l1_execution(std::string run_id, bool conflict_demo, bool mock_mode);
    void run_l2_elevation(std::string run_id, bool mock_mode);
    DeliveryReport run_post_execution_audit(
        const RunConfig& local_cfg,
        const std::string& proposal_md,
        const std::string& tier_label,
        const std::string& command,
        const CommandResult& cmd_res,
        const std::string& diff_preview,
        const std::string& exec_summary,
        bool mock_mode);

    nlohmann::json handle_get_config();
    nlohmann::json handle_post_config(const nlohmann::json& body);
    nlohmann::json handle_test_config(const nlohmann::json& body);
    nlohmann::json handle_get_sandbox();
    nlohmann::json handle_list_secrets();
    nlohmann::json handle_set_secret(const nlohmann::json& body);
    nlohmann::json handle_toggle_secret(const nlohmann::json& body);
    nlohmann::json handle_delete_secret(const nlohmann::json& body);
    nlohmann::json handle_post_workspace(const nlohmann::json& body);
    nlohmann::json handle_browse_workspace(const nlohmann::json& body);
    nlohmann::json handle_workspace_tree(const std::string& rel_path);
    nlohmann::json handle_workspace_file(const std::string& rel_path);
    nlohmann::json handle_workspace_git();
    nlohmann::json handle_save_docs(const nlohmann::json& body);
    nlohmann::json handle_list_templates();
    nlohmann::json handle_save_template(const nlohmann::json& body);
    nlohmann::json handle_delete_template(const nlohmann::json& body);
    nlohmann::json handle_instantiate_template(const nlohmann::json& body);
    nlohmann::json handle_list_sessions();
    nlohmann::json handle_new_session(const nlohmann::json& body);
    nlohmann::json handle_load_session(const nlohmann::json& body);
    nlohmann::json handle_rename_session(const nlohmann::json& body);
    nlohmann::json handle_delete_session(const nlohmann::json& body);
    nlohmann::json handle_stop_run();
    nlohmann::json handle_intent_chat(const nlohmann::json& body);
    nlohmann::json handle_push_proposal(const nlohmann::json& body);
    nlohmann::json handle_verify_plan(const nlohmann::json& body);
    nlohmann::json handle_approve_plan(const nlohmann::json& body);
    nlohmann::json handle_reject_plan(const nlohmann::json& body);
    nlohmann::json handle_escalate_l2(const nlohmann::json& body);
    nlohmann::json handle_rollback(const nlohmann::json& body);

    RunConfig config_;
    UserSettings settings_;
    std::filesystem::path user_config_path_;
    std::filesystem::path static_shell_dir_;
    SecretVault vault_;
    httplib::Server server_;
    std::mutex state_mu_;
    BridgeSessionState session_{};
    std::unique_ptr<JsonlEventLog> active_log_;
    std::mutex stream_mu_;
    std::deque<EphemeralStreamFrame> stream_ring_;
    std::uint64_t next_stream_id_{1};
    std::atomic<int> bound_port_{-1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> cancel_run_requested_{false};
    std::thread server_thread_;
    std::mutex worker_mu_;
    std::thread worker_thread_;
};

}  // namespace thermal
