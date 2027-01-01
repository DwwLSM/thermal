#include "thermal/user_settings.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <objbase.h>
#include <shobjidl.h>
#include <windows.h>
#endif

namespace thermal {

namespace {

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
}

void parse_endpoint_storage(const nlohmann::json& j, EndpointConfig& ep) {
    if (!j.is_object()) return;
    if (j.contains("base_url") && j["base_url"].is_string()) {
        ep.base_url = j["base_url"].get<std::string>();
    }
    if (j.contains("api_key") && j["api_key"].is_string()) {
        ep.api_key = j["api_key"].get<std::string>();
    }
    if (j.contains("api_key_env") && j["api_key_env"].is_string()) {
        ep.api_key_env = j["api_key_env"].get<std::string>();
    }
    if (j.contains("model") && j["model"].is_string()) {
        ep.model = j["model"].get<std::string>();
    }
    if (j.contains("timeout_ms") && j["timeout_ms"].is_number_integer()) {
        ep.timeout_ms = j["timeout_ms"].get<int>();
    }
    if (j.contains("compat") && j["compat"].is_object()) {
        const auto& c = j["compat"];
        if (c.contains("supports_developer_role") && c["supports_developer_role"].is_boolean()) {
            ep.compat.supports_developer_role = c["supports_developer_role"].get<bool>();
        }
        if (c.contains("max_tokens_field") && c["max_tokens_field"].is_string()) {
            ep.compat.max_tokens_field = c["max_tokens_field"].get<std::string>();
        }
        if (c.contains("thinking_format") && c["thinking_format"].is_string()) {
            ep.compat.thinking_format = c["thinking_format"].get<std::string>();
        }
    }
}

void apply_endpoint_update(const nlohmann::json& j, EndpointConfig& ep) {
    if (!j.is_object()) return;
    if (j.contains("base_url") && j["base_url"].is_string()) {
        ep.base_url = j["base_url"].get<std::string>();
    }
    if (j.contains("clear_api_key") && j["clear_api_key"].is_boolean() &&
        j["clear_api_key"].get<bool>()) {
        ep.api_key.clear();
    } else if (j.contains("api_key") && j["api_key"].is_string()) {
        const auto key = j["api_key"].get<std::string>();
        if (!key.empty()) {
            ep.api_key = key;
        }
    }
    if (j.contains("api_key_env") && j["api_key_env"].is_string()) {
        ep.api_key_env = j["api_key_env"].get<std::string>();
    }
    if (j.contains("model") && j["model"].is_string()) {
        ep.model = j["model"].get<std::string>();
    }
    if (j.contains("timeout_ms") && j["timeout_ms"].is_number_integer()) {
        ep.timeout_ms = j["timeout_ms"].get<int>();
    }
    if (j.contains("compat") && j["compat"].is_object()) {
        const auto& c = j["compat"];
        if (c.contains("supports_developer_role") && c["supports_developer_role"].is_boolean()) {
            ep.compat.supports_developer_role = c["supports_developer_role"].get<bool>();
        }
        if (c.contains("max_tokens_field") && c["max_tokens_field"].is_string()) {
            ep.compat.max_tokens_field = c["max_tokens_field"].get<std::string>();
        }
        if (c.contains("thinking_format") && c["thinking_format"].is_string()) {
            ep.compat.thinking_format = c["thinking_format"].get<std::string>();
        }
    }
}

nlohmann::json serialize_endpoint_storage(const EndpointConfig& ep) {
    return nlohmann::json{
        {"base_url", ep.base_url},
        {"api_key", ep.api_key},
        {"api_key_env", ep.api_key_env},
        {"model", ep.model},
        {"timeout_ms", ep.timeout_ms},
        {"compat",
         {
             {"supports_developer_role", ep.compat.supports_developer_role},
             {"max_tokens_field", ep.compat.max_tokens_field},
             {"thinking_format", ep.compat.thinking_format},
         }},
    };
}

nlohmann::json serialize_endpoint_masked(const EndpointConfig& ep) {
    const std::string env_key = ep.api_key_env.empty() ? std::string{} : get_env_str(ep.api_key_env.c_str());
    const bool has_direct = !ep.api_key.empty();
    const bool has_env = !env_key.empty();
    return nlohmann::json{
        {"base_url", ep.base_url},
        {"api_key_env", ep.api_key_env},
        {"has_api_key", has_direct || has_env},
        {"api_key_source", has_direct ? "config" : (has_env ? "env" : "none")},
        {"api_key_masked", has_direct ? UserSettings::mask_secret(ep.api_key)
                                      : (has_env ? UserSettings::mask_secret(env_key) : std::string{})},
        {"model", ep.model},
        {"timeout_ms", ep.timeout_ms},
        {"compat",
         {
             {"supports_developer_role", ep.compat.supports_developer_role},
             {"max_tokens_field", ep.compat.max_tokens_field},
             {"thinking_format", ep.compat.thinking_format},
         }},
    };
}

}  // namespace

UserSettings::UserSettings() {
    l1.base_url = "https://api.openai.com/v1";
    l1.api_key_env = "OPENAI_API_KEY";
    l1.model = "gpt-4o-mini";

    l2.base_url = "https://api.openai.com/v1";
    l2.api_key_env = "OPENAI_API_KEY";
    l2.model = "gpt-4o";
}

std::filesystem::path UserSettings::default_config_path() {
    const std::string override_dir = get_env_str("THERMAL_CONFIG_DIR");
    if (!override_dir.empty()) {
        return std::filesystem::path(override_dir) / "config.json";
    }
#ifdef _WIN32
    const std::string local_app_data = get_env_str("LOCALAPPDATA");
    if (!local_app_data.empty()) {
        return std::filesystem::path(local_app_data) / "Thermal" / "config.json";
    }
    const std::string user_profile = get_env_str("USERPROFILE");
    if (!user_profile.empty()) {
        return std::filesystem::path(user_profile) / "AppData" / "Local" / "Thermal" / "config.json";
    }
    return std::filesystem::temp_directory_path() / "Thermal" / "config.json";
#else
    const std::string xdg = get_env_str("XDG_CONFIG_HOME");
    if (!xdg.empty()) {
        return std::filesystem::path(xdg) / "thermal" / "config.json";
    }
    const std::string home = get_env_str("HOME");
    if (!home.empty()) {
        return std::filesystem::path(home) / ".config" / "thermal" / "config.json";
    }
    return std::filesystem::temp_directory_path() / "thermal" / "config.json";
#endif
}

std::string UserSettings::mask_secret(const std::string& secret) {
    if (secret.empty()) {
        return {};
    }
    if (secret.size() <= 6) {
        return "****";
    }
    return secret.substr(0, 3) + "****" + secret.substr(secret.size() - 4);
}

UserSettings UserSettings::from_storage_json(const nlohmann::json& j) {
    UserSettings s{};
    if (!j.is_object()) return s;

    if (j.contains("l1")) parse_endpoint_storage(j["l1"], s.l1);
    if (j.contains("l2")) parse_endpoint_storage(j["l2"], s.l2);

    if (j.contains("planner_tier") && j["planner_tier"].is_string()) {
        const auto t = j["planner_tier"].get<std::string>();
        s.planner_tier = (t == "L1" || t == "l1") ? TierKind::L1 : TierKind::L2;
    }
    if (j.contains("workspace_path") && j["workspace_path"].is_string()) {
        s.workspace_path = j["workspace_path"].get<std::string>();
    }
    if (j.contains("recent_workspaces") && j["recent_workspaces"].is_array()) {
        for (const auto& item : j["recent_workspaces"]) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                s.recent_workspaces.push_back(item.get<std::string>());
            }
        }
    }
    if (j.contains("mock_mode") && j["mock_mode"].is_boolean()) {
        s.mock_mode = j["mock_mode"].get<bool>();
    }
    return s;
}

nlohmann::json UserSettings::to_storage_json() const {
    return nlohmann::json{
        {"l1", serialize_endpoint_storage(l1)},
        {"l2", serialize_endpoint_storage(l2)},
        {"planner_tier", std::string(to_string(planner_tier))},
        {"workspace_path", workspace_path},
        {"recent_workspaces", recent_workspaces},
        {"mock_mode", mock_mode},
    };
}

nlohmann::json UserSettings::to_masked_json() const {
    return nlohmann::json{
        {"config_path", default_config_path().generic_string()},
        {"l1", serialize_endpoint_masked(l1)},
        {"l2", serialize_endpoint_masked(l2)},
        {"planner_tier", std::string(to_string(planner_tier))},
        {"workspace_path", workspace_path},
        {"recent_workspaces", recent_workspaces},
        {"mock_mode", mock_mode},
    };
}

void UserSettings::apply_update_json(const nlohmann::json& j) {
    if (!j.is_object()) return;

    // Convenience shared fields if UI sends a single base_url / api_key for both tiers
    if (j.contains("base_url") && j["base_url"].is_string()) {
        const auto url = j["base_url"].get<std::string>();
        l1.base_url = url;
        l2.base_url = url;
    }
    if (j.contains("clear_api_key") && j["clear_api_key"].is_boolean() &&
        j["clear_api_key"].get<bool>()) {
        l1.api_key.clear();
        l2.api_key.clear();
    } else if (j.contains("api_key") && j["api_key"].is_string()) {
        const auto key = j["api_key"].get<std::string>();
        if (!key.empty()) {
            l1.api_key = key;
            l2.api_key = key;
        }
    }
    if (j.contains("l1_model") && j["l1_model"].is_string()) {
        l1.model = j["l1_model"].get<std::string>();
    }
    if (j.contains("l2_model") && j["l2_model"].is_string()) {
        l2.model = j["l2_model"].get<std::string>();
    }
    if (j.contains("compat") && j["compat"].is_object()) {
        nlohmann::json wrapper{{"compat", j["compat"]}};
        apply_endpoint_update(wrapper, l1);
        apply_endpoint_update(wrapper, l2);
    }

    if (j.contains("l1")) apply_endpoint_update(j["l1"], l1);
    if (j.contains("l2")) apply_endpoint_update(j["l2"], l2);

    if (j.contains("planner_tier") && j["planner_tier"].is_string()) {
        const auto t = j["planner_tier"].get<std::string>();
        planner_tier = (t == "L1" || t == "l1") ? TierKind::L1 : TierKind::L2;
    }
    if (j.contains("workspace_path") && j["workspace_path"].is_string()) {
        const auto wp = j["workspace_path"].get<std::string>();
        if (!wp.empty()) {
            workspace_path = wp;
            record_recent_workspace(wp);
        }
    }
    if (j.contains("mock_mode") && j["mock_mode"].is_boolean()) {
        mock_mode = j["mock_mode"].get<bool>();
    }
}

void UserSettings::record_recent_workspace(const std::string& normalized_path) {
    if (normalized_path.empty()) return;
    recent_workspaces.erase(
        std::remove(recent_workspaces.begin(), recent_workspaces.end(), normalized_path),
        recent_workspaces.end());
    recent_workspaces.insert(recent_workspaces.begin(), normalized_path);
    if (recent_workspaces.size() > 8) {
        recent_workspaces.resize(8);
    }
}

UserSettings UserSettings::load(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        return UserSettings{};
    }
    std::ifstream in(path);
    if (!in.is_open()) {
        return UserSettings{};
    }
    try {
        nlohmann::json parsed;
        in >> parsed;
        return from_storage_json(parsed);
    } catch (...) {
        return UserSettings{};
    }
}

bool UserSettings::save(const std::filesystem::path& path) const {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out << to_storage_json().dump(2) << '\n';
    out.flush();
    return out.good();
}

RunConfig UserSettings::to_run_config(const RunConfig& base) const {
    RunConfig cfg = base;
    cfg.l1 = l1;
    cfg.l2 = l2;
    cfg.planner_tier = planner_tier;
    cfg.mock_mode = mock_mode;
    if (!workspace_path.empty() && std::filesystem::exists(workspace_path)) {
        cfg.workspace_root = std::filesystem::weakly_canonical(workspace_path);
    }
    return cfg;
}

FolderBrowseResult browse_for_workspace_folder(const std::string& initial_dir) {
    FolderBrowseResult out{};
#ifdef _WIN32
    out.supported = true;
    const HRESULT hr_init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool did_init = SUCCEEDED(hr_init);

    IFileOpenDialog* dialog = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_IFileOpenDialog,
        reinterpret_cast<void**>(&dialog));
    if (FAILED(hr) || !dialog) {
        out.error = "Unable to create Windows folder picker dialog";
        if (did_init) CoUninitialize();
        return out;
    }

    DWORD options = 0;
    if (SUCCEEDED(dialog->GetOptions(&options))) {
        dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
    }
    dialog->SetTitle(L"Select Thermal Workspace Folder");

    if (!initial_dir.empty()) {
        std::filesystem::path init_path(initial_dir);
        if (std::filesystem::exists(init_path)) {
            IShellItem* init_item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(
                    init_path.wstring().c_str(), nullptr, IID_IShellItem,
                    reinterpret_cast<void**>(&init_item))) && init_item) {
                dialog->SetFolder(init_item);
                init_item->Release();
            }
        }
    }

    hr = dialog->Show(nullptr);
    if (SUCCEEDED(hr)) {
        IShellItem* result_item = nullptr;
        if (SUCCEEDED(dialog->GetResult(&result_item)) && result_item) {
            PWSTR raw_path = nullptr;
            if (SUCCEEDED(result_item->GetDisplayName(SIGDN_FILESYSPATH, &raw_path)) && raw_path) {
                const int needed = WideCharToMultiByte(CP_UTF8, 0, raw_path, -1, nullptr, 0, nullptr, nullptr);
                if (needed > 1) {
                    std::string utf8(static_cast<std::size_t>(needed - 1), '\0');
                    WideCharToMultiByte(CP_UTF8, 0, raw_path, -1, utf8.data(), needed, nullptr, nullptr);
                    out.selected = true;
                    out.path = std::filesystem::path(utf8).generic_string();
                }
                CoTaskMemFree(raw_path);
            }
            result_item->Release();
        }
    } else if (hr != HRESULT_FROM_WIN32(ERROR_CANCELLED)) {
        out.error = "Folder picker dialog failed";
    }

    dialog->Release();
    if (did_init) CoUninitialize();
    return out;
#else
    (void)initial_dir;
    out.supported = false;
    out.error = "Native OS folder picker is currently supported on Windows; enter path directly";
    return out;
#endif
}

}  // namespace thermal
