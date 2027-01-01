#include <cassert>
#include <filesystem>
#include <iostream>

#include "thermal/user_settings.hpp"

using namespace thermal;

int main() {
    const auto cfg_dir = std::filesystem::temp_directory_path() / "thermal_test_user_settings";
    std::filesystem::remove_all(cfg_dir);
    const auto cfg_path = cfg_dir / "config.json";

    // 1. Default values and secret masking
    assert(UserSettings::mask_secret("").empty());
    assert(UserSettings::mask_secret("short") == "****");
    assert(UserSettings::mask_secret("sk-1234567890abcd") == "sk-****abcd");

    UserSettings s{};
    assert(s.planner_tier == TierKind::L2);
    assert(!s.mock_mode);

    // 2. Apply update & save to OS config file
    s.apply_update_json({
        {"base_url", "https://api.deepseek.com/v1"},
        {"api_key", "sk-live-secret-9988"},
        {"l1_model", "deepseek-chat"},
        {"l2_model", "deepseek-reasoner"},
        {"compat",
         {
             {"supports_developer_role", false},
             {"max_tokens_field", "max_tokens"},
             {"thinking_format", "reasoning_content"},
         }},
        {"workspace_path", "C:/projects/demo"},
    });
    assert(s.save(cfg_path));
    assert(std::filesystem::exists(cfg_path));

    // 3. Reload from disk & verify masked JSON NEVER contains raw secret
    auto loaded = UserSettings::load(cfg_path);
    assert(loaded.l1.base_url == "https://api.deepseek.com/v1");
    assert(loaded.l1.model == "deepseek-chat");
    assert(loaded.l2.model == "deepseek-reasoner");
    assert(loaded.l2.compat.supports_developer_role == false);
    assert(loaded.l2.compat.thinking_format == "reasoning_content");
    assert(loaded.workspace_path == "C:/projects/demo");

    const auto masked = loaded.to_masked_json();
    const std::string masked_str = masked.dump();
    assert(masked_str.find("sk-live-secret-9988") == std::string::npos);
    assert(masked["l1"]["has_api_key"] == true);
    assert(masked["l1"]["api_key_masked"] == "sk-****9988");

    // 4. Updating other fields with empty api_key MUST preserve existing key
    loaded.apply_update_json({
        {"api_key", ""},
        {"l1_model", "deepseek-chat-v3"},
    });
    assert(loaded.l1.api_key == "sk-live-secret-9988");
    assert(loaded.l1.model == "deepseek-chat-v3");

    // 5. Explicit clear_api_key clears key
    loaded.apply_update_json({{"clear_api_key", true}});
    assert(loaded.l1.api_key.empty());
    assert(loaded.l2.api_key.empty());

    // 6. Recent workspaces deduplicated and capped at 8
    for (int i = 0; i < 12; ++i) {
        loaded.record_recent_workspace("C:/ws/" + std::to_string(i));
    }
    assert(loaded.recent_workspaces.size() == 8);
    assert(loaded.recent_workspaces.front() == "C:/ws/11");

    std::filesystem::remove_all(cfg_dir);
    std::cout << "test_user_settings PASSED\n";
    return 0;
}
