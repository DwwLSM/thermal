#include "thermal/intent_template.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace thermal {

namespace {

std::string trim(std::string_view sv) {
    std::size_t s = 0;
    while (s < sv.size() && std::isspace(static_cast<unsigned char>(sv[s]))) ++s;
    std::size_t e = sv.size();
    while (e > s && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(s, e - s));
}

std::string utc_now_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

std::string humanize_param_label(const std::string& name) {
    std::string out;
    bool cap_next = true;
    for (char c : name) {
        if (c == '_' || c == '-') {
            out.push_back(' ');
            cap_next = true;
        } else {
            out.push_back(cap_next
                              ? static_cast<char>(std::toupper(static_cast<unsigned char>(c)))
                              : c);
            cap_next = false;
        }
    }
    return out.empty() ? name : out;
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

std::vector<IntentTemplate> make_builtin_templates() {
    std::vector<IntentTemplate> out;

    IntentTemplate bugfix{};
    bugfix.slug = "bugfix-surgical";
    bugfix.title = "Surgical Bugfix with Regression Guard";
    bugfix.description =
        "Tightly scoped fix preserving public APIs and proving completion with an automated test command.";
    bugfix.track = "bugfix";
    bugfix.runtime = "none";
    bugfix.builtin = true;
    bugfix.updated_at = "2026-01-01T00:00:00Z";
    bugfix.params = {
        {"target_symbol", "Target Symbol", "add(a, b)", "Function or component to fix"},
        {"target_file", "Target File", "src/calc.py", "Primary file expected to change"},
        {"test_command", "Verification Command", "python tests/test_calc.py", "Command that must exit 0"},
    };
    bugfix.body =
        "# Proposal — Fix {{target_symbol}}\n\n"
        "## Objective\n"
        "Fix `{{target_symbol}}` in `{{target_file}}` so that `{{test_command}}` passes cleanly.\n\n"
        "## Invariants\n"
        "- Preserve existing public function signatures and exports.\n"
        "- Keep changes minimal and strictly scoped to the verified root cause.\n\n"
        "## Non-Goals\n"
        "- Do not modify `proposal.md` or unrelated modules.\n"
        "- Do not introduce new external runtime dependencies.\n\n"
        "## Acceptance\n"
        "- `{{test_command}}` exits with code 0.\n";
    out.push_back(std::move(bugfix));

    IntentTemplate php_app{};
    php_app.slug = "php-sqlite-webapp";
    php_app.title = "Full-Stack PHP + SQLite Web App";
    php_app.description =
        "Parameterized PHP + SQLite application with XSS/SQLi invariants, syntax lint, and multi-route UX checks.";
    php_app.track = "web-php";
    php_app.runtime = "php-preview";
    php_app.builtin = true;
    php_app.updated_at = "2026-01-01T00:00:00Z";
    php_app.params = {
        {"app_name", "App Name", "Task Tracker", "User-facing application title"},
        {"entity", "Entity", "task", "Primary database record noun"},
        {"routes", "Routes", "/index.php, /about.php", "Required pages/routes"},
    };
    php_app.body =
        "# Proposal — {{app_name}}\n\n"
        "## Objective\n"
        "Build a clean full-stack PHP + SQLite web application (`{{app_name}}`) managing `{{entity}}` records across routes `{{routes}}`.\n\n"
        "## Invariants\n"
        "- Escape all rendered user content with `htmlspecialchars(..., ENT_QUOTES, 'UTF-8')` to prevent XSS.\n"
        "- Use prepared statements / parameterized SQL queries for all SQLite reads and writes.\n"
        "- Preserve clean PRG (Post/Redirect/Get) flow and zero PHP notices or JS console errors.\n\n"
        "## Non-Goals\n"
        "- Do not modify `proposal.md`.\n"
        "- Do not require external CDN assets or remote backend servers.\n\n"
        "## Acceptance\n"
        "- `php -l` passes with 0 syntax errors across all `.php` files.\n"
        "- Creating and viewing a `{{entity}}` persists in SQLite with 0 PHP/JS errors.\n";
    out.push_back(std::move(php_app));

    return out;
}

}  // namespace

nlohmann::json IntentTemplateParam::to_json() const {
    return nlohmann::json{
        {"name", name},
        {"label", label.empty() ? humanize_param_label(name) : label},
        {"default_value", default_value},
        {"description", description},
    };
}

nlohmann::json IntentTemplate::to_json() const {
    nlohmann::json p_arr = nlohmann::json::array();
    for (const auto& p : params) {
        p_arr.push_back(p.to_json());
    }
    return nlohmann::json{
        {"slug", slug},
        {"title", title},
        {"description", description},
        {"track", track},
        {"runtime", runtime.empty() ? std::string{"none"} : runtime},
        {"params", std::move(p_arr)},
        {"body", body},
        {"updated_at", updated_at},
        {"builtin", builtin},
    };
}

IntentTemplateStore::IntentTemplateStore(std::filesystem::path workspace_root)
    : workspace_root_(std::move(workspace_root)) {}

std::filesystem::path IntentTemplateStore::templates_dir() const {
    return workspace_root_ / ".thermal" / "templates";
}

std::string IntentTemplateStore::sanitize_slug(const std::string& raw) {
    std::string out;
    bool prev_dash = false;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(std::tolower(ch)));
            prev_dash = false;
        } else if (ch == '-' || ch == '_' || std::isspace(ch) || ch == '/') {
            if (!out.empty() && !prev_dash) {
                out.push_back('-');
                prev_dash = true;
            }
        }
        if (out.size() >= 64) break;
    }
    while (!out.empty() && (out.back() == '-' || out.back() == '_')) {
        out.pop_back();
    }
    return out;
}

bool IntentTemplateStore::is_valid_slug(const std::string& slug) {
    if (slug.empty() || slug.size() > 64) return false;
    for (unsigned char ch : slug) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                        ch == '-' || ch == '_';
        if (!ok) return false;
    }
    return true;
}

std::vector<IntentTemplateParam> IntentTemplateStore::discover_params(
    const std::string& body,
    const std::vector<IntentTemplateParam>& existing) {
    std::vector<IntentTemplateParam> out;
    std::set<std::string> seen;

    for (const auto& p : existing) {
        const std::string n = trim(p.name);
        if (n.empty() || seen.count(n) > 0) continue;
        seen.insert(n);
        IntentTemplateParam copy = p;
        copy.name = n;
        if (copy.label.empty()) copy.label = humanize_param_label(n);
        out.push_back(std::move(copy));
    }

    std::size_t pos = 0;
    while ((pos = body.find("{{", pos)) != std::string::npos) {
        const auto end = body.find("}}", pos + 2);
        if (end == std::string::npos) break;
        const std::string raw = trim(body.substr(pos + 2, end - (pos + 2)));
        pos = end + 2;
        if (raw.empty() || raw.size() > 48) continue;
        bool valid = true;
        for (unsigned char c : raw) {
            if (!(std::isalnum(c) || c == '_' || c == '-')) {
                valid = false;
                break;
            }
        }
        if (valid && seen.count(raw) == 0) {
            seen.insert(raw);
            out.push_back(IntentTemplateParam{raw, humanize_param_label(raw), "", ""});
        }
    }
    return out;
}

std::optional<IntentTemplate> IntentTemplateStore::parse_markdown(
    const std::string& raw,
    const std::string& fallback_slug) {
    const std::string cleaned = trim(raw);
    if (cleaned.empty()) return std::nullopt;

    IntentTemplate tmpl{};
    tmpl.slug = sanitize_slug(fallback_slug);
    tmpl.track = "general";

    std::string body = cleaned;
    if (cleaned.rfind("---", 0) == 0) {
        const auto first_nl = cleaned.find('\n');
        if (first_nl != std::string::npos) {
            const auto close_pos = cleaned.find("\n---", first_nl);
            if (close_pos != std::string::npos) {
                const std::string fm = cleaned.substr(first_nl + 1, close_pos - (first_nl + 1));
                auto after = close_pos + 4;
                if (after < cleaned.size() && cleaned[after] == '\r') ++after;
                if (after < cleaned.size() && cleaned[after] == '\n') ++after;
                body = trim(cleaned.substr(after));

                std::istringstream iss(fm);
                std::string line;
                while (std::getline(iss, line)) {
                    const auto colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    const std::string key = trim(line.substr(0, colon));
                    const std::string val = trim(line.substr(colon + 1));
                    if (key == "slug" && !val.empty()) {
                        tmpl.slug = sanitize_slug(val);
                    } else if (key == "title") {
                        tmpl.title = val;
                    } else if (key == "description") {
                        tmpl.description = val;
                    } else if (key == "track" && !val.empty()) {
                        tmpl.track = val;
                    } else if (key == "runtime" && !val.empty()) {
                        tmpl.runtime = (val == "php-preview") ? "php-preview" : "none";
                    } else if (key == "updated_at") {
                        tmpl.updated_at = val;
                    } else if (key == "params" && !val.empty()) {
                        // Format: name=default | name2=default2  OR comma-separated
                        std::string spec = val;
                        const char delim = spec.find('|') != std::string::npos ? '|' : ',';
                        std::stringstream ss(spec);
                        std::string item;
                        while (std::getline(ss, item, delim)) {
                            const std::string t = trim(item);
                            if (t.empty()) continue;
                            const auto eq = t.find('=');
                            IntentTemplateParam p{};
                            if (eq != std::string::npos) {
                                p.name = trim(t.substr(0, eq));
                                p.default_value = trim(t.substr(eq + 1));
                            } else {
                                p.name = t;
                            }
                            p.label = humanize_param_label(p.name);
                            if (!p.name.empty()) tmpl.params.push_back(std::move(p));
                        }
                    }
                }
            }
        }
    }

    if (body.empty()) return std::nullopt;
    tmpl.body = body + "\n";

    if (tmpl.title.empty()) {
        std::istringstream bss(tmpl.body);
        std::string first_line;
        while (std::getline(bss, first_line)) {
            const std::string t = trim(first_line);
            if (!t.empty()) {
                std::string stripped = t;
                while (!stripped.empty() && (stripped.front() == '#' || stripped.front() == ' ')) {
                    stripped.erase(stripped.begin());
                }
                tmpl.title = stripped.empty() ? tmpl.slug : stripped;
                break;
            }
        }
    }
    if (tmpl.slug.empty()) {
        tmpl.slug = sanitize_slug(tmpl.title);
    }
    if (tmpl.slug.empty()) {
        tmpl.slug = "custom-template";
    }
    if (tmpl.title.empty()) {
        tmpl.title = tmpl.slug;
    }
    tmpl.params = discover_params(tmpl.body, tmpl.params);
    if (tmpl.updated_at.empty()) {
        tmpl.updated_at = utc_now_iso();
    }
    return tmpl;
}

std::string IntentTemplateStore::serialize_markdown(const IntentTemplate& tmpl) {
    std::ostringstream oss;
    oss << "---\n";
    oss << "slug: " << tmpl.slug << "\n";
    oss << "title: " << tmpl.title << "\n";
    oss << "description: " << tmpl.description << "\n";
    oss << "track: " << (tmpl.track.empty() ? "general" : tmpl.track) << "\n";
    if (!tmpl.runtime.empty() && tmpl.runtime != "none") {
        oss << "runtime: " << tmpl.runtime << "\n";
    }
    if (!tmpl.params.empty()) {
        oss << "params: ";
        for (std::size_t i = 0; i < tmpl.params.size(); ++i) {
            if (i > 0) oss << " | ";
            oss << tmpl.params[i].name;
            if (!tmpl.params[i].default_value.empty()) {
                oss << "=" << tmpl.params[i].default_value;
            }
        }
        oss << "\n";
    }
    oss << "updated_at: " << (tmpl.updated_at.empty() ? utc_now_iso() : tmpl.updated_at) << "\n";
    oss << "---\n";
    oss << trim(tmpl.body) << "\n";
    return oss.str();
}

std::optional<IntentTemplate> IntentTemplateStore::extract_from_chat_reply(
    const std::string& reply_text) {
    const std::vector<std::string> fences = {"```template", "```thermal-template"};
    for (const auto& f : fences) {
        const auto pos = reply_text.find(f);
        if (pos == std::string::npos) continue;
        const auto line_end = reply_text.find('\n', pos);
        if (line_end == std::string::npos) continue;
        const auto close = reply_text.find("```", line_end + 1);
        if (close == std::string::npos || close <= line_end + 1) continue;
        const std::string block = reply_text.substr(line_end + 1, close - (line_end + 1));
        if (auto parsed = parse_markdown(block)) {
            return parsed;
        }
    }
    return std::nullopt;
}

std::string IntentTemplateStore::render_body(
    const IntentTemplate& tmpl,
    const nlohmann::json& values) {
    std::string rendered = tmpl.body;
    const auto params = discover_params(tmpl.body, tmpl.params);
    for (const auto& p : params) {
        std::string val = p.default_value;
        if (values.is_object() && values.contains(p.name) && values[p.name].is_string()) {
            const std::string provided = trim(values[p.name].get<std::string>());
            if (!provided.empty()) {
                val = provided;
            }
        }
        if (val.empty()) {
            val = "<" + p.name + ">";
        }
        const std::string token = "{{" + p.name + "}}";
        std::size_t pos = 0;
        while ((pos = rendered.find(token, pos)) != std::string::npos) {
            rendered.replace(pos, token.size(), val);
            pos += val.size();
        }
    }
    return rendered;
}

std::vector<IntentTemplate> IntentTemplateStore::list_all() const {
    std::vector<IntentTemplate> user_templates;
    std::set<std::string> seen_slugs;
    const auto dir = templates_dir();
    std::error_code ec;
    if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() != ".md") continue;
            const std::string stem = entry.path().stem().string();
            if (!is_valid_slug(stem)) continue;
            const std::string raw = read_text(entry.path());
            auto parsed = parse_markdown(raw, stem);
            if (!parsed) continue;
            parsed->slug = stem;
            parsed->builtin = false;
            seen_slugs.insert(parsed->slug);
            user_templates.push_back(std::move(*parsed));
        }
    }

    std::sort(user_templates.begin(), user_templates.end(), [](const IntentTemplate& a, const IntentTemplate& b) {
        if (a.updated_at != b.updated_at) return a.updated_at > b.updated_at;
        return a.slug < b.slug;
    });

    for (auto& b : make_builtin_templates()) {
        if (seen_slugs.count(b.slug) == 0) {
            user_templates.push_back(std::move(b));
        }
    }
    return user_templates;
}

std::optional<IntentTemplate> IntentTemplateStore::get(const std::string& slug) const {
    const std::string clean = sanitize_slug(slug);
    if (!is_valid_slug(clean)) return std::nullopt;
    const auto p = templates_dir() / (clean + ".md");
    std::error_code ec;
    if (std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec)) {
        if (auto parsed = parse_markdown(read_text(p), clean)) {
            parsed->slug = clean;
            parsed->builtin = false;
            return parsed;
        }
    }
    for (const auto& b : make_builtin_templates()) {
        if (b.slug == clean) return b;
    }
    return std::nullopt;
}

bool IntentTemplateStore::save(
    IntentTemplate tmpl,
    IntentTemplate* saved_out,
    std::string* error_out) const {
    tmpl.slug = sanitize_slug(tmpl.slug.empty() ? tmpl.title : tmpl.slug);
    if (!is_valid_slug(tmpl.slug)) {
        if (error_out) *error_out = "Template slug must contain lowercase letters, digits, '-' or '_'";
        return false;
    }
    if (trim(tmpl.body).empty()) {
        if (error_out) *error_out = "Template markdown body cannot be empty";
        return false;
    }
    if (trim(tmpl.title).empty()) {
        tmpl.title = tmpl.slug;
    }
    if (trim(tmpl.track).empty()) {
        tmpl.track = "general";
    }
    tmpl.runtime = (trim(tmpl.runtime) == "php-preview") ? "php-preview" : "none";
    tmpl.params = discover_params(tmpl.body, tmpl.params);
    tmpl.updated_at = utc_now_iso();
    tmpl.builtin = false;

    const auto dir = templates_dir();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (error_out) *error_out = "Failed to create .thermal/templates directory: " + ec.message();
        return false;
    }

    const auto path = dir / (tmpl.slug + ".md");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        if (error_out) *error_out = "Unable to write template file: " + path.string();
        return false;
    }
    out << serialize_markdown(tmpl);
    out.close();
    if (saved_out) *saved_out = tmpl;
    return true;
}

bool IntentTemplateStore::remove(const std::string& slug, std::string* error_out) const {
    const std::string clean = sanitize_slug(slug);
    if (!is_valid_slug(clean)) {
        if (error_out) *error_out = "Invalid template slug";
        return false;
    }
    const auto path = templates_dir() / (clean + ".md");
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        if (error_out) *error_out = "Custom template not found: " + clean;
        return false;
    }
    const bool ok = std::filesystem::remove(path, ec);
    if (!ok && error_out) {
        *error_out = "Failed to delete template: " + ec.message();
    }
    return ok;
}

}  // namespace thermal
