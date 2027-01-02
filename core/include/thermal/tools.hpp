#pragma once

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/phase.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/secret_vault.hpp"
#include "thermal/tier.hpp"
#include "thermal/tool_contract.hpp"

namespace thermal {

struct FileObservation final {
    std::string normalized_rel_path;
    std::string content_sha256;
    bool exists{false};
};

// Computes hex-encoded SHA-256 using OpenSSL EVP.
std::string sha256_hex(std::string_view data);

// Anti-self-escalation path guard: blocks writes to .git/hooks, .git/*, .thermal/*,
// and host config / secret locations even in workspace-write mode.
[[nodiscard]] bool is_anti_self_escalation_path(
    const std::string& norm_rel,
    const std::filesystem::path& abs_path = {});

class AtomicToolRuntime final {
public:
    AtomicToolRuntime(
        std::filesystem::path workspace_root,
        CommandPolicyConfig command_policy,
        ICommandRunner& command_runner);

    void set_approved_allowlist(const std::vector<std::string>& allowlist);
    void set_secret_context(
        std::vector<std::pair<std::string, std::string>> authorized_env,
        std::shared_ptr<SecretRedactor> redactor);
    void set_cancel_flag(std::atomic<bool>* cancel_flag) noexcept { cancel_flag_ = cancel_flag; }
    [[nodiscard]] const std::set<std::string>& approved_allowlist() const noexcept {
        return approved_allowlist_;
    }

    [[nodiscard]] const std::unordered_map<std::string, FileObservation>& observations() const noexcept {
        return observations_;
    }

    [[nodiscard]] std::optional<std::string> normalize_workspace_path(
        const std::string& raw_path,
        std::filesystem::path* out_abs = nullptr) const;

    // Allowed in Planning & Executing (L1, L2)
    [[nodiscard]] ToolResult read_file(const nlohmann::json& args);
    [[nodiscard]] ToolResult search_repo(const nlohmann::json& args);
    [[nodiscard]] ToolResult list_dir(const nlohmann::json& args);
    [[nodiscard]] ToolResult glob_files(const nlohmann::json& args);

    // Compute a line-level unified diff between two text snapshots.
    [[nodiscard]] static std::string compute_unified_diff(
        const std::string& path,
        const std::string& before,
        const std::string& after);

    // Allowed in Planning (read-only allowlist) or Executing (executing allowlist)
    [[nodiscard]] ToolResult run_cmd_planning(
        const PhaseToken<phase::Planning>& token,
        const nlohmann::json& args);

    template <ExecutionTier Tier>
    [[nodiscard]] ToolResult run_cmd_executing(
        const PhaseToken<phase::Executing<Tier>>& token,
        const nlohmann::json& args) {
        (void)token;
        return run_cmd_impl(args, command_policy_.executing_allowlist, false);
    }

    // Allowed in Planning ONLY -> writes plan.md and transitions to PreFilterCheck
    [[nodiscard]] std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> draft_plan(
        PhaseToken<phase::Planning>&& token,
        const nlohmann::json& args);

    // Allowed in Executing<Tier> ONLY -> enforces read-before-edit, hash match, allowlist,
    // blocks proposal.md, and blocks plan.md edits under L1 (and forces update_plan for L2).
    template <ExecutionTier Tier>
    [[nodiscard]] ToolResult edit_file(
        const PhaseToken<phase::Executing<Tier>>& token,
        const nlohmann::json& args) {
        return invoke_edit_file(token, args, [this](const nlohmann::json& a) {
            return edit_file_impl(a, Tier::kind);
        });
    }

    // Allowed in Executing<TierL1> ONLY -> emits structured escalation and halts L1 mutations.
    [[nodiscard]] std::pair<ToolResult, PhaseToken<phase::Escalated>> escalate(
        PhaseToken<phase::Executing<TierL1>>&& token,
        const nlohmann::json& args);

    // Allowed in Executing<TierL2> ONLY -> updates plan.md with citations and resets to PreFilterCheck.
    [[nodiscard]] std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> update_plan(
        PhaseToken<phase::Executing<TierL2>>&& token,
        const nlohmann::json& args);

    // Build tier-specific compile-time dispatch tables bound to an active Executing<Tier> token.
    [[nodiscard]] ToolDispatchTable<TierL1> make_l1_dispatch(
        const PhaseToken<phase::Executing<TierL1>>& token);

    [[nodiscard]] ToolDispatchTable<TierL2> make_l2_dispatch(
        const PhaseToken<phase::Executing<TierL2>>& token);

private:
    [[nodiscard]] ToolResult edit_file_impl(const nlohmann::json& args, TierKind tier);
    [[nodiscard]] ToolResult run_cmd_impl(
        const nlohmann::json& args,
        const std::vector<std::string>& allowlist,
        bool read_only);
    [[nodiscard]] ToolResult write_plan_file(const std::string& content);

    std::filesystem::path workspace_root_;
    CommandPolicyConfig command_policy_;
    ICommandRunner& command_runner_;
    std::set<std::string> approved_allowlist_;
    std::unordered_map<std::string, FileObservation> observations_;
    std::vector<std::pair<std::string, std::string>> authorized_env_;
    std::shared_ptr<SecretRedactor> redactor_;
    std::atomic<bool>* cancel_flag_{nullptr};
};

}  // namespace thermal
