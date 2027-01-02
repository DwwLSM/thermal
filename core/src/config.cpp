#include "thermal/config.hpp"

#include <fstream>
#include <stdexcept>

namespace thermal {

namespace {

EndpointCompat parse_compat(const nlohmann::json& j) {
    EndpointCompat c{};
    if (j.contains("supports_developer_role") && j["supports_developer_role"].is_boolean()) {
        c.supports_developer_role = j["supports_developer_role"].get<bool>();
    }
    if (j.contains("max_tokens_field") && j["max_tokens_field"].is_string()) {
        c.max_tokens_field = j["max_tokens_field"].get<std::string>();
    }
    if (j.contains("thinking_format") && j["thinking_format"].is_string()) {
        c.thinking_format = j["thinking_format"].get<std::string>();
    }
    return c;
}

EndpointConfig parse_endpoint(const nlohmann::json& j, const EndpointConfig& defaults) {
    EndpointConfig ep = defaults;
    if (j.contains("base_url") && j["base_url"].is_string()) {
        ep.base_url = j["base_url"].get<std::string>();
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
        ep.compat = parse_compat(j["compat"]);
    }
    return ep;
}

nlohmann::json serialize_endpoint(const EndpointConfig& ep) {
    return nlohmann::json{
        {"base_url", ep.base_url},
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

}  // namespace

RunConfig RunConfig::from_json(const nlohmann::json& j) {
    RunConfig cfg{};
    cfg.l2.model = "gpt-4o";

    if (!j.is_object()) {
        throw std::invalid_argument("RunConfig JSON must be an object");
    }

    if (j.contains("workspace_root") && j["workspace_root"].is_string()) {
        cfg.workspace_root = j["workspace_root"].get<std::string>();
    }
    if (j.contains("runs_dir") && j["runs_dir"].is_string()) {
        cfg.runs_dir = j["runs_dir"].get<std::string>();
    }
    if (j.contains("planner_tier") && j["planner_tier"].is_string()) {
        const auto tier_str = j["planner_tier"].get<std::string>();
        if (tier_str == "L1" || tier_str == "l1") {
            cfg.planner_tier = TierKind::L1;
        } else if (tier_str == "L2" || tier_str == "l2") {
            cfg.planner_tier = TierKind::L2;
        } else {
            throw std::invalid_argument("Invalid planner_tier: " + tier_str);
        }
    }
    if (j.contains("l1") && j["l1"].is_object()) {
        cfg.l1 = parse_endpoint(j["l1"], cfg.l1);
    }
    if (j.contains("l2") && j["l2"].is_object()) {
        cfg.l2 = parse_endpoint(j["l2"], cfg.l2);
    }
    if (j.contains("budgets") && j["budgets"].is_object()) {
        const auto& b = j["budgets"];
        if (b.contains("max_iterations")) cfg.budgets.max_iterations = b["max_iterations"].get<int>();
        if (b.contains("max_plan_rejections")) {
            cfg.budgets.max_plan_rejections = b["max_plan_rejections"].get<int>();
        }
        if (b.contains("max_wall_time_sec")) {
            cfg.budgets.max_wall_time_sec = b["max_wall_time_sec"].get<int>();
        }
        if (b.contains("max_total_tokens")) {
            cfg.budgets.max_total_tokens = b["max_total_tokens"].get<std::uint64_t>();
        }
        if (b.contains("max_consecutive_timeouts")) {
            cfg.budgets.max_consecutive_timeouts = b["max_consecutive_timeouts"].get<int>();
        }
    }
    if (j.contains("command_policy") && j["command_policy"].is_object()) {
        const auto& cp = j["command_policy"];
        if (cp.contains("planning_read_only_allowlist") && cp["planning_read_only_allowlist"].is_array()) {
            cfg.command_policy.planning_read_only_allowlist =
                cp["planning_read_only_allowlist"].get<std::vector<std::string>>();
        }
        if (cp.contains("executing_allowlist") && cp["executing_allowlist"].is_array()) {
            cfg.command_policy.executing_allowlist =
                cp["executing_allowlist"].get<std::vector<std::string>>();
        }
        if (cp.contains("default_timeout_ms")) {
            cfg.command_policy.default_timeout_ms = cp["default_timeout_ms"].get<int>();
        }
        if (cp.contains("max_output_bytes")) {
            cfg.command_policy.max_output_bytes = cp["max_output_bytes"].get<std::size_t>();
        }
        if (cp.contains("execution_mode") && cp["execution_mode"].is_string()) {
            cfg.command_policy.execution_mode =
                parse_execution_mode(cp["execution_mode"].get<std::string>());
        }
        if (cp.contains("strict_mode") && cp["strict_mode"].is_boolean()) {
            cfg.command_policy.strict_mode = cp["strict_mode"].get<bool>();
        }
        if (cp.contains("allow_network") && cp["allow_network"].is_boolean()) {
            cfg.command_policy.allow_network = cp["allow_network"].get<bool>();
        }
        if (cp.contains("deny_patterns") && cp["deny_patterns"].is_array()) {
            cfg.command_policy.deny_patterns = cp["deny_patterns"].get<std::vector<std::string>>();
        }
        if (cp.contains("ask_patterns") && cp["ask_patterns"].is_array()) {
            cfg.command_policy.ask_patterns = cp["ask_patterns"].get<std::vector<std::string>>();
        }
    }
    if (j.contains("enable_git_snapshot") && j["enable_git_snapshot"].is_boolean()) {
        cfg.enable_git_snapshot = j["enable_git_snapshot"].get<bool>();
    }
    if (j.contains("mock_mode") && j["mock_mode"].is_boolean()) {
        cfg.mock_mode = j["mock_mode"].get<bool>();
    }

    return cfg;
}

RunConfig RunConfig::load_from_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Unable to open config file: " + path.string());
    }
    nlohmann::json parsed;
    in >> parsed;
    return from_json(parsed);
}

nlohmann::json RunConfig::to_json() const {
    return nlohmann::json{
        {"workspace_root", workspace_root.generic_string()},
        {"runs_dir", runs_dir.generic_string()},
        {"planner_tier", std::string(to_string(planner_tier))},
        {"l1", serialize_endpoint(l1)},
        {"l2", serialize_endpoint(l2)},
        {"budgets",
         {
             {"max_iterations", budgets.max_iterations},
             {"max_plan_rejections", budgets.max_plan_rejections},
             {"max_wall_time_sec", budgets.max_wall_time_sec},
             {"max_total_tokens", budgets.max_total_tokens},
             {"max_consecutive_timeouts", budgets.max_consecutive_timeouts},
         }},
        {"command_policy",
         {
             {"planning_read_only_allowlist", command_policy.planning_read_only_allowlist},
             {"executing_allowlist", command_policy.executing_allowlist},
             {"default_timeout_ms", command_policy.default_timeout_ms},
             {"max_output_bytes", command_policy.max_output_bytes},
             {"execution_mode", std::string(to_string(command_policy.execution_mode))},
             {"strict_mode", command_policy.strict_mode},
             {"allow_network", command_policy.allow_network},
             {"deny_patterns", command_policy.deny_patterns},
             {"ask_patterns", command_policy.ask_patterns},
         }},
        {"enable_git_snapshot", enable_git_snapshot},
        {"mock_mode", mock_mode},
    };
}

}  // namespace thermal
