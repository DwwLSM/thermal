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

void parse_compat(const nlohmann::json& c, EndpointCompat& compat) {
    if (!c.is_object()) return;
    if (c.contains("supports_developer_role") && c["supports_developer_role"].is_boolean()) {
        compat.supports_developer_role = c["supports_developer_role"].get<bool>();
    }
    if (c.contains("max_tokens_field") && c["max_tokens_field"].is_string()) {
        compat.max_tokens_field = c["max_tokens_field"].get<std::string>();
    }
    if (c.contains("thinking_format") && c["thinking_format"].is_string()) {
        compat.thinking_format = c["thinking_format"].get<std::string>();
    }
}

nlohmann::json serialize_compat(const EndpointCompat& compat) {
    return nlohmann::json{
        {"supports_developer_role", compat.supports_developer_role},
        {"max_tokens_field", compat.max_tokens_field},
        {"thinking_format", compat.thinking_format},
    };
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
    if (j.contains("compat")) {
        parse_compat(j["compat"], ep.compat);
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
    if (j.contains("compat")) {
        parse_compat(j["compat"], ep.compat);
    }
}

nlohmann::json serialize_endpoint_storage(const EndpointConfig& ep) {
    return nlohmann::json{
        {"base_url", ep.base_url},
        {"api_key", ep.api_key},
        {"api_key_env", ep.api_key_env},
        {"model", ep.model},
        {"timeout_ms", ep.timeout_ms},
        {"compat", serialize_compat(ep.compat)},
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
        {"compat", serialize_compat(ep.compat)},
    };
}

ProviderProfile parse_provider_storage(const nlohmann::json& j) {
    ProviderProfile p{};
    if (!j.is_object()) return p;
    p.id = j.value("id", std::string{});
    p.name = j.value("name", std::string{});
    p.preset = j.value("preset", std::string{"custom"});
    p.base_url = j.value("base_url", std::string{});
    p.api_key = j.value("api_key", std::string{});
    p.api_key_env = j.value("api_key_env", std::string{});
    p.timeout_ms = j.value("timeout_ms", 60000);
    if (j.contains("models") && j["models"].is_array()) {
        for (const auto& m : j["models"]) {
            if (m.is_string() && !m.get<std::string>().empty()) {
                p.models.push_back(m.get<std::string>());
            }
        }
    }
    if (j.contains("compat")) {
        parse_compat(j["compat"], p.compat);
    }
    return p;
}

nlohmann::json serialize_provider_storage(const ProviderProfile& p) {
    return nlohmann::json{
        {"id", p.id},
        {"name", p.name},
        {"preset", p.preset},
        {"base_url", p.base_url},
        {"api_key", p.api_key},
        {"api_key_env", p.api_key_env},
        {"models", p.models},
        {"timeout_ms", p.timeout_ms},
        {"compat", serialize_compat(p.compat)},
    };
}

nlohmann::json serialize_provider_masked(const ProviderProfile& p) {
    const std::string env_key = p.api_key_env.empty() ? std::string{} : get_env_str(p.api_key_env.c_str());
    const bool has_direct = !p.api_key.empty();
    const bool has_env = !env_key.empty();
    return nlohmann::json{
        {"id", p.id},
        {"name", p.name},
        {"preset", p.preset},
        {"base_url", p.base_url},
        {"api_key_env", p.api_key_env},
        {"has_api_key", has_direct || has_env},
        {"api_key_source", has_direct ? "config" : (has_env ? "env" : "none")},
        {"api_key_masked", has_direct ? UserSettings::mask_secret(p.api_key)
                                      : (has_env ? UserSettings::mask_secret(env_key) : std::string{})},
        {"models", p.models},
        {"timeout_ms", p.timeout_ms},
        {"compat", serialize_compat(p.compat)},
    };
}

std::vector<ProviderProfile> default_providers() {
    ProviderProfile deepseek{};
    deepseek.id = "deepseek";
    deepseek.name = "DeepSeek";
    deepseek.preset = "deepseek";
    deepseek.base_url = "https://api.deepseek.com/v1";
    deepseek.api_key_env = "DEEPSEEK_API_KEY";
    deepseek.models = {"deepseek-chat", "deepseek-reasoner"};
    deepseek.compat.supports_developer_role = false;
    deepseek.compat.max_tokens_field = "max_tokens";
    deepseek.compat.thinking_format = "reasoning_content";

    ProviderProfile openai{};
    openai.id = "openai";
    openai.name = "OpenAI";
    openai.preset = "openai";
    openai.base_url = "https://api.openai.com/v1";
    openai.api_key_env = "OPENAI_API_KEY";
    openai.models = {"gpt-4o-mini", "gpt-4o", "o3-mini"};
    openai.compat.supports_developer_role = true;
    openai.compat.max_tokens_field = "max_tokens";
    openai.compat.thinking_format = "none";

    ProviderProfile ollama{};
    ollama.id = "ollama";
    ollama.name = "Ollama (Local)";
    ollama.preset = "ollama";
    ollama.base_url = "http://127.0.0.1:11434/v1";
    ollama.api_key_env = "";
    ollama.models = {"qwen2.5-coder:14b", "deepseek-r1:14b"};
    ollama.compat.supports_developer_role = false;
    ollama.compat.max_tokens_field = "max_tokens";
    ollama.compat.thinking_format = "think_tags";

    return {deepseek, openai, ollama};
}

const ProviderProfile* find_provider(
    const std::vector<ProviderProfile>& list,
    const std::string& id) {
    if (id.empty()) return nullptr;
    for (const auto& p : list) {
        if (p.id == id) return &p;
    }
    return nullptr;
}

EndpointConfig merge_provider_endpoint(
    const EndpointConfig& base,
    const ProviderProfile* prof) {
    if (!prof) return base;
    EndpointConfig out = base;
    if (!prof->base_url.empty()) out.base_url = prof->base_url;
    if (!prof->api_key.empty()) out.api_key = prof->api_key;
    if (!prof->api_key_env.empty()) out.api_key_env = prof->api_key_env;
    out.timeout_ms = prof->timeout_ms > 0 ? prof->timeout_ms : base.timeout_ms;
    out.compat = prof->compat;
    if (out.model.empty() && !prof->models.empty()) {
        out.model = prof->models.front();
    }
    return out;
}

}  // namespace

UserSettings::UserSettings() {
    l1.base_url = "https://api.openai.com/v1";
    l1.api_key_env = "OPENAI_API_KEY";
    l1.model = "gpt-4o-mini";

    l2.base_url = "https://api.openai.com/v1";
    l2.api_key_env = "OPENAI_API_KEY";
    l2.model = "gpt-4o";

    intent = l2;
    providers = default_providers();
    permissions.executing_allowlist = CommandPolicyConfig{}.executing_allowlist;
    permissions.max_iterations = 24;
    permissions.max_plan_rejections = 3;
    permissions.auto_rollback = true;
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
    if (j.contains("intent")) {
        parse_endpoint_storage(j["intent"], s.intent);
    } else {
        s.intent = s.l2;
    }

    if (j.contains("providers") && j["providers"].is_array() && !j["providers"].empty()) {
        s.providers.clear();
        for (const auto& pj : j["providers"]) {
            auto prof = parse_provider_storage(pj);
            if (!prof.id.empty()) {
                s.providers.push_back(std::move(prof));
            }
        }
    }
    if (j.contains("intent_provider_id") && j["intent_provider_id"].is_string()) {
        s.intent_provider_id = j["intent_provider_id"].get<std::string>();
    }
    if (j.contains("l1_provider_id") && j["l1_provider_id"].is_string()) {
        s.l1_provider_id = j["l1_provider_id"].get<std::string>();
    }
    if (j.contains("l2_provider_id") && j["l2_provider_id"].is_string()) {
        s.l2_provider_id = j["l2_provider_id"].get<std::string>();
    }

    if (j.contains("permissions") && j["permissions"].is_object()) {
        const auto& perm = j["permissions"];
        if (perm.contains("executing_allowlist") && perm["executing_allowlist"].is_array()) {
            s.permissions.executing_allowlist.clear();
            for (const auto& item : perm["executing_allowlist"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    s.permissions.executing_allowlist.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("deny_patterns") && perm["deny_patterns"].is_array()) {
            s.permissions.deny_patterns.clear();
            for (const auto& item : perm["deny_patterns"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    s.permissions.deny_patterns.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("ask_patterns") && perm["ask_patterns"].is_array()) {
            s.permissions.ask_patterns.clear();
            for (const auto& item : perm["ask_patterns"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    s.permissions.ask_patterns.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("execution_mode") && perm["execution_mode"].is_string()) {
            s.permissions.execution_mode = parse_execution_mode(perm["execution_mode"].get<std::string>());
        }
        if (perm.contains("strict_mode") && perm["strict_mode"].is_boolean()) {
            s.permissions.strict_mode = perm["strict_mode"].get<bool>();
        }
        if (perm.contains("allow_network") && perm["allow_network"].is_boolean()) {
            s.permissions.allow_network = perm["allow_network"].get<bool>();
        }
        if (perm.contains("max_iterations") && perm["max_iterations"].is_number_integer()) {
            s.permissions.max_iterations = std::clamp(perm["max_iterations"].get<int>(), 2, 200);
        }
        if (perm.contains("max_plan_rejections") && perm["max_plan_rejections"].is_number_integer()) {
            s.permissions.max_plan_rejections = std::clamp(perm["max_plan_rejections"].get<int>(), 1, 20);
        }
        if (perm.contains("auto_rollback") && perm["auto_rollback"].is_boolean()) {
            s.permissions.auto_rollback = perm["auto_rollback"].get<bool>();
        }
    }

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
    nlohmann::json provs = nlohmann::json::array();
    for (const auto& p : providers) {
        provs.push_back(serialize_provider_storage(p));
    }
    return nlohmann::json{
        {"l1", serialize_endpoint_storage(l1)},
        {"l2", serialize_endpoint_storage(l2)},
        {"intent", serialize_endpoint_storage(intent)},
        {"providers", std::move(provs)},
        {"intent_provider_id", intent_provider_id},
        {"l1_provider_id", l1_provider_id},
        {"l2_provider_id", l2_provider_id},
        {"permissions",
         {
             {"executing_allowlist", permissions.executing_allowlist},
             {"deny_patterns", permissions.deny_patterns},
             {"ask_patterns", permissions.ask_patterns},
             {"execution_mode", std::string(to_string(permissions.execution_mode))},
             {"strict_mode", permissions.strict_mode},
             {"allow_network", permissions.allow_network},
             {"max_iterations", permissions.max_iterations},
             {"max_plan_rejections", permissions.max_plan_rejections},
             {"auto_rollback", permissions.auto_rollback},
         }},
        {"planner_tier", std::string(to_string(planner_tier))},
        {"workspace_path", workspace_path},
        {"recent_workspaces", recent_workspaces},
        {"mock_mode", mock_mode},
    };
}

nlohmann::json UserSettings::to_masked_json() const {
    nlohmann::json provs = nlohmann::json::array();
    for (const auto& p : providers) {
        provs.push_back(serialize_provider_masked(p));
    }
    return nlohmann::json{
        {"config_path", default_config_path().generic_string()},
        {"l1", serialize_endpoint_masked(resolve_l1_endpoint())},
        {"l2", serialize_endpoint_masked(resolve_l2_endpoint())},
        {"intent", serialize_endpoint_masked(resolve_intent_endpoint())},
        {"providers", std::move(provs)},
        {"intent_provider_id", intent_provider_id},
        {"l1_provider_id", l1_provider_id},
        {"l2_provider_id", l2_provider_id},
        {"permissions",
         {
             {"executing_allowlist", permissions.executing_allowlist},
             {"deny_patterns", permissions.deny_patterns},
             {"ask_patterns", permissions.ask_patterns},
             {"execution_mode", std::string(to_string(permissions.execution_mode))},
             {"strict_mode", permissions.strict_mode},
             {"allow_network", permissions.allow_network},
             {"max_iterations", permissions.max_iterations},
             {"max_plan_rejections", permissions.max_plan_rejections},
             {"auto_rollback", permissions.auto_rollback},
         }},
        {"planner_tier", std::string(to_string(planner_tier))},
        {"workspace_path", workspace_path},
        {"recent_workspaces", recent_workspaces},
        {"mock_mode", mock_mode},
        {"sandbox", probe_os_sandbox_capabilities().to_json()},
    };
}

EndpointConfig UserSettings::resolve_intent_endpoint() const {
    const auto* prof = find_provider(providers, intent_provider_id);
    if (prof) {
        return merge_provider_endpoint(intent, prof);
    }
    return intent.base_url.empty() ? resolve_l2_endpoint() : intent;
}

EndpointConfig UserSettings::resolve_l1_endpoint() const {
    const auto* prof = find_provider(providers, l1_provider_id);
    return prof ? merge_provider_endpoint(l1, prof) : l1;
}

EndpointConfig UserSettings::resolve_l2_endpoint() const {
    const auto* prof = find_provider(providers, l2_provider_id);
    return prof ? merge_provider_endpoint(l2, prof) : l2;
}

void UserSettings::apply_update_json(const nlohmann::json& j) {
    if (!j.is_object()) return;

    // Provider profiles update (preserving existing secret keys when incoming api_key is empty)
    if (j.contains("providers") && j["providers"].is_array()) {
        std::vector<ProviderProfile> next_list;
        for (const auto& pj : j["providers"]) {
            if (!pj.is_object()) continue;
            const std::string id = pj.value("id", std::string{});
            if (id.empty()) continue;

            ProviderProfile prof{};
            if (const auto* existing = find_provider(providers, id)) {
                prof = *existing;
            }
            prof.id = id;
            if (pj.contains("name") && pj["name"].is_string()) prof.name = pj["name"].get<std::string>();
            if (pj.contains("preset") && pj["preset"].is_string()) prof.preset = pj["preset"].get<std::string>();
            if (pj.contains("base_url") && pj["base_url"].is_string()) prof.base_url = pj["base_url"].get<std::string>();
            if (pj.contains("api_key_env") && pj["api_key_env"].is_string()) {
                prof.api_key_env = pj["api_key_env"].get<std::string>();
            }
            if (pj.contains("clear_api_key") && pj["clear_api_key"].is_boolean() &&
                pj["clear_api_key"].get<bool>()) {
                prof.api_key.clear();
            } else if (pj.contains("api_key") && pj["api_key"].is_string()) {
                const auto key = pj["api_key"].get<std::string>();
                if (!key.empty()) prof.api_key = key;
            }
            if (pj.contains("timeout_ms") && pj["timeout_ms"].is_number_integer()) {
                prof.timeout_ms = pj["timeout_ms"].get<int>();
            }
            if (pj.contains("models") && pj["models"].is_array()) {
                prof.models.clear();
                for (const auto& m : pj["models"]) {
                    if (m.is_string() && !m.get<std::string>().empty()) {
                        prof.models.push_back(m.get<std::string>());
                    }
                }
            }
            if (pj.contains("compat")) {
                parse_compat(pj["compat"], prof.compat);
            }
            next_list.push_back(std::move(prof));
        }
        if (!next_list.empty()) {
            providers = std::move(next_list);
        }
    }

    if (j.contains("intent_provider_id") && j["intent_provider_id"].is_string()) {
        intent_provider_id = j["intent_provider_id"].get<std::string>();
    }
    if (j.contains("l1_provider_id") && j["l1_provider_id"].is_string()) {
        l1_provider_id = j["l1_provider_id"].get<std::string>();
    }
    if (j.contains("l2_provider_id") && j["l2_provider_id"].is_string()) {
        l2_provider_id = j["l2_provider_id"].get<std::string>();
    }

    // Convenience shared fields if caller sends a single base_url / api_key for tiers
    if (j.contains("base_url") && j["base_url"].is_string()) {
        const auto url = j["base_url"].get<std::string>();
        l1.base_url = url;
        l2.base_url = url;
        intent.base_url = url;
    }
    if (j.contains("clear_api_key") && j["clear_api_key"].is_boolean() &&
        j["clear_api_key"].get<bool>()) {
        l1.api_key.clear();
        l2.api_key.clear();
        intent.api_key.clear();
    } else if (j.contains("api_key") && j["api_key"].is_string()) {
        const auto key = j["api_key"].get<std::string>();
        if (!key.empty()) {
            l1.api_key = key;
            l2.api_key = key;
            intent.api_key = key;
        }
    }
    if (j.contains("l1_model") && j["l1_model"].is_string()) {
        l1.model = j["l1_model"].get<std::string>();
    }
    if (j.contains("l2_model") && j["l2_model"].is_string()) {
        l2.model = j["l2_model"].get<std::string>();
    }
    if (j.contains("intent_model") && j["intent_model"].is_string()) {
        intent.model = j["intent_model"].get<std::string>();
    }
    if (j.contains("compat") && j["compat"].is_object()) {
        nlohmann::json wrapper{{"compat", j["compat"]}};
        apply_endpoint_update(wrapper, l1);
        apply_endpoint_update(wrapper, l2);
        apply_endpoint_update(wrapper, intent);
    }

    if (j.contains("l1")) apply_endpoint_update(j["l1"], l1);
    if (j.contains("l2")) apply_endpoint_update(j["l2"], l2);
    if (j.contains("intent")) apply_endpoint_update(j["intent"], intent);

    // Sync resolved provider endpoints back into l1/l2/intent for consistent downstream access
    if (!l1_provider_id.empty()) l1 = resolve_l1_endpoint();
    if (!l2_provider_id.empty()) l2 = resolve_l2_endpoint();
    if (!intent_provider_id.empty()) intent = resolve_intent_endpoint();

    if (j.contains("permissions") && j["permissions"].is_object()) {
        const auto& perm = j["permissions"];
        if (perm.contains("executing_allowlist") && perm["executing_allowlist"].is_array()) {
            permissions.executing_allowlist.clear();
            for (const auto& item : perm["executing_allowlist"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    permissions.executing_allowlist.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("deny_patterns") && perm["deny_patterns"].is_array()) {
            permissions.deny_patterns.clear();
            for (const auto& item : perm["deny_patterns"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    permissions.deny_patterns.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("ask_patterns") && perm["ask_patterns"].is_array()) {
            permissions.ask_patterns.clear();
            for (const auto& item : perm["ask_patterns"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    permissions.ask_patterns.push_back(item.get<std::string>());
                }
            }
        }
        if (perm.contains("execution_mode") && perm["execution_mode"].is_string()) {
            permissions.execution_mode = parse_execution_mode(perm["execution_mode"].get<std::string>());
        }
        if (perm.contains("strict_mode") && perm["strict_mode"].is_boolean()) {
            permissions.strict_mode = perm["strict_mode"].get<bool>();
        }
        if (perm.contains("allow_network") && perm["allow_network"].is_boolean()) {
            permissions.allow_network = perm["allow_network"].get<bool>();
        }
        if (perm.contains("max_iterations") && perm["max_iterations"].is_number_integer()) {
            permissions.max_iterations = std::clamp(perm["max_iterations"].get<int>(), 2, 200);
        }
        if (perm.contains("max_plan_rejections") && perm["max_plan_rejections"].is_number_integer()) {
            permissions.max_plan_rejections = std::clamp(perm["max_plan_rejections"].get<int>(), 1, 20);
        }
        if (perm.contains("auto_rollback") && perm["auto_rollback"].is_boolean()) {
            permissions.auto_rollback = perm["auto_rollback"].get<bool>();
        }
    }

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
    cfg.l1 = resolve_l1_endpoint();
    cfg.l2 = resolve_l2_endpoint();
    cfg.planner_tier = planner_tier;
    cfg.mock_mode = mock_mode;
    cfg.budgets.max_iterations = permissions.max_iterations;
    cfg.budgets.max_plan_rejections = permissions.max_plan_rejections;
    if (!permissions.executing_allowlist.empty()) {
        cfg.command_policy.executing_allowlist = permissions.executing_allowlist;
    }
    cfg.command_policy.deny_patterns = permissions.deny_patterns;
    cfg.command_policy.ask_patterns = permissions.ask_patterns;
    cfg.command_policy.execution_mode = permissions.execution_mode;
    cfg.command_policy.strict_mode = permissions.strict_mode;
    cfg.command_policy.allow_network = permissions.allow_network;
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
