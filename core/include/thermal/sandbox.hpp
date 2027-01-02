#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace thermal {

enum class ExecutionMode {
    ReadOnly,
    WorkspaceWrite,
    DangerFullAccess,
};

[[nodiscard]] std::string_view to_string(ExecutionMode mode) noexcept;
[[nodiscard]] ExecutionMode parse_execution_mode(std::string_view value) noexcept;

enum class IsolationLevel {
    Full,
    Partial,
    None,
};

[[nodiscard]] std::string_view to_string(IsolationLevel level) noexcept;

enum class PolicyDecision {
    Allow,
    Ask,
    Deny,
};

[[nodiscard]] std::string_view to_string(PolicyDecision decision) noexcept;

struct SandboxCapabilities final {
    IsolationLevel level{IsolationLevel::None};
    std::string backend{"none"};
    std::string os;
    bool process_tree_kill{false};
    bool env_scrubbing{true};
    bool network_isolated{false};
    bool filesystem_confined{false};
    std::string detail;

    [[nodiscard]] nlohmann::json to_json() const;
};

// Probes the host OS for real isolation primitives (Linux bwrap/Landlock, macOS Seatbelt,
// Windows Job Object + Restricted Token). Never exaggerates the active boundary.
[[nodiscard]] SandboxCapabilities probe_os_sandbox_capabilities();

struct SandboxPolicy final {
    ExecutionMode mode{ExecutionMode::WorkspaceWrite};
    bool strict_mode{false};     // Hard-block command execution when OS isolation is unavailable (level == None)
    bool interactive{false};     // Headless / unattended defaults to fail-closed (auto-deny Ask)
    bool allow_network{false};   // Denied by default in workspace-write unless explicitly approved
    std::vector<std::string> deny_patterns;
    std::vector<std::string> ask_patterns;
    std::vector<std::string> allow_patterns;
    // Optional interactive approver (only invoked when interactive == true).
    std::function<bool(const std::string& command, const std::string& reason)> ask_approver;
};

struct PolicyEvaluation final {
    PolicyDecision decision{PolicyDecision::Deny};
    std::string reason;
    std::string matched_rule;

    [[nodiscard]] nlohmann::json to_json() const;
};

struct CommandRequest final {
    std::string command;
    std::filesystem::path working_dir;
    std::chrono::milliseconds timeout{30000};
    std::size_t max_output_bytes{32768};
    bool read_only_phase{false};
    bool scrub_env{true};
    std::vector<std::pair<std::string, std::string>> extra_env;
    std::optional<SandboxPolicy> policy_override;
    std::atomic<bool>* cancel_flag{nullptr};
};

struct CommandResult final {
    bool allowed{false};
    PolicyDecision policy_decision{PolicyDecision::Deny};
    IsolationLevel isolation_level{IsolationLevel::None};
    std::string sandbox_backend;
    bool timed_out{false};
    bool cancelled{false};
    bool output_truncated{false};
    int exit_code{-1};
    std::string stdout_text;
    std::string stderr_text;
    std::string rejection_reason;
    std::int64_t duration_ms{0};
};

// Parse a command string into direct argv tokens, rejecting shell metacharacters and
// Windows cmd.exe bypasses (%VAR%, !VAR!, ^, redirection, chaining, subshells).
[[nodiscard]] bool parse_safe_argv(
    std::string_view command,
    std::vector<std::string>& out_argv,
    std::string& out_error);

// OS-level isolation & policy seam.
class ISandbox {
public:
    virtual ~ISandbox() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual SandboxCapabilities capabilities() const = 0;
    [[nodiscard]] virtual PolicyEvaluation evaluate_policy(
        const std::string& command,
        const SandboxPolicy& policy) const = 0;
    [[nodiscard]] virtual bool is_command_allowed(
        const std::string& command,
        const std::vector<std::string>& allowlist) const = 0;
};

class ICommandRunner {
public:
    virtual ~ICommandRunner() = default;
    [[nodiscard]] virtual CommandResult run(
        const CommandRequest& request,
        const std::vector<std::string>& allowlist) = 0;
};

// Deterministic policy engine + honest OS capability reporter (Linux bwrap/Landlock,
// macOS Seatbelt, Windows Job Object + Restricted Token).
class AllowlistSandbox : public ISandbox {
public:
    AllowlistSandbox();
    explicit AllowlistSandbox(SandboxCapabilities forced_capabilities);

    [[nodiscard]] std::string name() const override { return capabilities_.backend; }
    [[nodiscard]] SandboxCapabilities capabilities() const override { return capabilities_; }
    [[nodiscard]] PolicyEvaluation evaluate_policy(
        const std::string& command,
        const SandboxPolicy& policy) const override;
    [[nodiscard]] bool is_command_allowed(
        const std::string& command,
        const std::vector<std::string>& allowlist) const override;

    static void set_default_policy(const SandboxPolicy& policy);
    [[nodiscard]] static SandboxPolicy default_policy();

private:
    SandboxCapabilities capabilities_;
};

// Alias highlighting the v0.3.0 OS-aware sandbox seam.
using OsSandbox = AllowlistSandbox;

class LocalCommandRunner final : public ICommandRunner {
public:
    explicit LocalCommandRunner(const ISandbox& sandbox) : sandbox_(sandbox) {}
    LocalCommandRunner(const ISandbox& sandbox, SandboxPolicy default_policy)
        : sandbox_(sandbox), default_policy_(std::move(default_policy)) {}

    void set_policy(SandboxPolicy policy) { default_policy_ = std::move(policy); }
    [[nodiscard]] const SandboxPolicy& policy() const noexcept { return default_policy_; }

    [[nodiscard]] CommandResult run(
        const CommandRequest& request,
        const std::vector<std::string>& allowlist) override;

private:
    const ISandbox& sandbox_;
    SandboxPolicy default_policy_{};
};

}  // namespace thermal
