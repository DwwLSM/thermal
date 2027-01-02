#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/sandbox.hpp"
#include "thermal/tier.hpp"

namespace thermal {

struct EndpointCompat final {
    bool supports_developer_role = true;
    std::string max_tokens_field = "max_tokens";  // e.g. "max_tokens" or "max_completion_tokens"
    std::string thinking_format = "none";         // e.g. "none", "reasoning_content", "think_tags"
};

struct EndpointConfig final {
    std::string base_url = "https://api.openai.com/v1";
    std::string api_key_env = "OPENAI_API_KEY";
    std::string api_key{};  // Optional direct key from OS user config (never stored inside target repos)
    std::string model = "gpt-4o-mini";
    int timeout_ms = 60000;
    EndpointCompat compat{};
};

struct BudgetConfig final {
    int max_iterations = 24;
    int max_plan_rejections = 3;
    int max_wall_time_sec = 600;
    std::uint64_t max_total_tokens = 250000;
    int max_consecutive_timeouts = 2;
};

struct CommandPolicyConfig final {
    std::vector<std::string> planning_read_only_allowlist = {
        "git status",
        "git diff",
        "git log",
        "cmake --version",
        "ctest --show-only",
    };
    std::vector<std::string> executing_allowlist = {
        "cmake",
        "ctest",
        "ninja",
        "git status",
        "git diff",
        "git log",
        "pnpm",
        "npm",
        "node",
        "python",
    };
    int default_timeout_ms = 30000;
    std::size_t max_output_bytes = 32768;
    ExecutionMode execution_mode = ExecutionMode::WorkspaceWrite;
    bool strict_mode = false;
    bool allow_network = false;
    std::vector<std::string> deny_patterns{};
    std::vector<std::string> ask_patterns{};
};

struct RunConfig final {
    std::filesystem::path workspace_root = std::filesystem::current_path();
    std::filesystem::path runs_dir = "runs";
    TierKind planner_tier = TierKind::L2;  // Defaults to L2 to prevent low-quality initial plan churn
    EndpointConfig l1{};
    EndpointConfig l2{};
    BudgetConfig budgets{};
    CommandPolicyConfig command_policy{};
    bool enable_git_snapshot = true;
    bool mock_mode = false;

    static RunConfig from_json(const nlohmann::json& j);
    static RunConfig load_from_file(const std::filesystem::path& path);
    nlohmann::json to_json() const;
};

}  // namespace thermal
