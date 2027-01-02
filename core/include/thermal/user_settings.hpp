#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"

namespace thermal {

struct ProviderProfile final {
    std::string id;
    std::string name;
    std::string preset;  // "deepseek", "openai", "openrouter", "ollama", "vllm", "custom"
    std::string base_url;
    std::string api_key;
    std::string api_key_env;
    std::vector<std::string> models;
    int timeout_ms{60000};
    EndpointCompat compat{};
};

struct PermissionsSettings final {
    std::vector<std::string> executing_allowlist;
    std::vector<std::string> deny_patterns;
    std::vector<std::string> ask_patterns;
    ExecutionMode execution_mode{ExecutionMode::WorkspaceWrite};
    bool strict_mode{false};
    bool allow_network{false};
    int max_iterations{24};
    int max_plan_rejections{3};
    bool auto_rollback{true};
};

struct UserSettings final {
    EndpointConfig l1{};
    EndpointConfig l2{};
    EndpointConfig intent{};
    std::vector<ProviderProfile> providers;
    std::string intent_provider_id;
    std::string l1_provider_id;
    std::string l2_provider_id;
    PermissionsSettings permissions{};
    TierKind planner_tier{TierKind::L2};
    std::string workspace_path;
    std::vector<std::string> recent_workspaces;
    bool mock_mode{false};

    UserSettings();

    // OS-specific user config path (never inside a target Git repo):
    // Windows: %LOCALAPPDATA%\Thermal\config.json
    // Unix:    $XDG_CONFIG_HOME/thermal/config.json or ~/.config/thermal/config.json
    // Override for isolated tests via THERMAL_CONFIG_DIR env var.
    static std::filesystem::path default_config_path();

    static UserSettings load(const std::filesystem::path& path = default_config_path());
    bool save(const std::filesystem::path& path = default_config_path()) const;

    // Mask secret API keys for safe GET /api/config exposure (never emits raw plaintext secret).
    static std::string mask_secret(const std::string& secret);

    // Apply partial JSON update from POST /api/config without clobbering existing keys unless specified.
    void apply_update_json(const nlohmann::json& j);

    void record_recent_workspace(const std::string& normalized_path);

    // Resolve effective endpoint for intent/l1/l2 (honoring provider profile if referenced).
    [[nodiscard]] EndpointConfig resolve_intent_endpoint() const;
    [[nodiscard]] EndpointConfig resolve_l1_endpoint() const;
    [[nodiscard]] EndpointConfig resolve_l2_endpoint() const;

    // Build a RunConfig combining defaults + persisted user settings.
    RunConfig to_run_config(const RunConfig& base = RunConfig{}) const;

    // Masked representation safe to send to browser UI.
    nlohmann::json to_masked_json() const;

    // Full representation for OS user config file persistence only.
    nlohmann::json to_storage_json() const;
    static UserSettings from_storage_json(const nlohmann::json& j);
};

// Native OS folder picker (Windows IFileOpenDialog FOS_PICKFOLDERS).
struct FolderBrowseResult final {
    bool supported{false};
    bool selected{false};
    std::string path;
    std::string error;
};

FolderBrowseResult browse_for_workspace_folder(const std::string& initial_dir = {});

}  // namespace thermal
