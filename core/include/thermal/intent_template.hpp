#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace thermal {

struct IntentTemplateParam final {
    std::string name;
    std::string label;
    std::string default_value;
    std::string description;

    nlohmann::json to_json() const;
};

struct IntentTemplate final {
    std::string slug;
    std::string title;
    std::string description;
    std::string track{"general"};
    std::string runtime{"none"};
    std::vector<IntentTemplateParam> params;
    std::string body;
    std::string updated_at;
    bool builtin{false};

    nlohmann::json to_json() const;
};

// Manages reusable parameterized Intent & Guarantee Templates under
// <workspace_root>/.thermal/templates/<slug>.md (plus built-in starter templates).
class IntentTemplateStore final {
public:
    explicit IntentTemplateStore(std::filesystem::path workspace_root);

    [[nodiscard]] std::filesystem::path templates_dir() const;
    [[nodiscard]] std::vector<IntentTemplate> list_all() const;
    [[nodiscard]] std::optional<IntentTemplate> get(const std::string& slug) const;

    // Saves (creates or overwrites) <workspace_root>/.thermal/templates/<slug>.md.
    [[nodiscard]] bool save(
        IntentTemplate tmpl,
        IntentTemplate* saved_out = nullptr,
        std::string* error_out = nullptr) const;

    [[nodiscard]] bool remove(const std::string& slug, std::string* error_out = nullptr) const;

    // Substitutes {{param}} placeholders with provided values (falling back to param.default_value).
    [[nodiscard]] static std::string render_body(
        const IntentTemplate& tmpl,
        const nlohmann::json& values);

    // Parses YAML-style frontmatter + markdown body into an IntentTemplate.
    [[nodiscard]] static std::optional<IntentTemplate> parse_markdown(
        const std::string& raw,
        const std::string& fallback_slug = {});

    [[nodiscard]] static std::string serialize_markdown(const IntentTemplate& tmpl);

    // Extracts a ```template ... ``` fenced block from an Intent collaborator reply, if present.
    [[nodiscard]] static std::optional<IntentTemplate> extract_from_chat_reply(
        const std::string& reply_text);

    [[nodiscard]] static std::string sanitize_slug(const std::string& raw);
    [[nodiscard]] static bool is_valid_slug(const std::string& slug);
    [[nodiscard]] static std::vector<IntentTemplateParam> discover_params(
        const std::string& body,
        const std::vector<IntentTemplateParam>& existing = {});

private:
    std::filesystem::path workspace_root_;
};

}  // namespace thermal
