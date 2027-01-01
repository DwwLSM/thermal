#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"

namespace thermal {

struct UserSettings final {
    EndpointConfig l1{};
    EndpointConfig l2{};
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

    // Build a RunConfig combining defaults + persisted user settings.
    RunConfig to_run_config(const RunConfig& base = RunConfig{}) const;

    // Masked representation safe to send to browser UI.
    nlohmann::json to_masked_json() const;

    // Full representation for OS user config file persistence only.
    nlohmann::json to_storage_json() const;
    static UserSettings from_storage_json(const nlohmann::json& j);
};

// Native OS folder picker (Windows IFileOpenDialog FOS_PICKFOLDERS).
// Returns std::nullopt if cancelled or unsupported on platform.
struct FolderBrowseResult final {
    bool supported{false};
    bool selected{false};
    std::string path;
    std::string error;
};

FolderBrowseResult browse_for_workspace_folder(const std::string& initial_dir = {});

}  // namespace thermal
