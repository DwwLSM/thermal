#include "thermal/prefilter.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <regex>
#include <sstream>

#include "thermal/tools.hpp"

namespace thermal {

namespace {

std::string trim(std::string_view sv) {
    std::size_t s = 0;
    while (s < sv.size() && std::isspace(static_cast<unsigned char>(sv[s]))) ++s;
    std::size_t e = sv.size();
    while (e > s && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(s, e - s));
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string strip_ticks_and_quotes(std::string s) {
    s = trim(s);
    while (s.size() >= 2 &&
           ((s.front() == '`' && s.back() == '`') ||
            (s.front() == '"' && s.back() == '"') ||
            (s.front() == '\'' && s.back() == '\''))) {
        s = trim(s.substr(1, s.size() - 2));
    }
    return s;
}

std::string strip_bullet_prefix(std::string line) {
    line = trim(line);
    if (line.size() >= 2 && (line[0] == '-' || line[0] == '*') && std::isspace(static_cast<unsigned char>(line[1]))) {
        return trim(line.substr(2));
    }
    std::size_t i = 0;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
    if (i > 0 && i + 1 < line.size() && (line[i] == '.' || line[i] == ')') &&
        std::isspace(static_cast<unsigned char>(line[i + 1]))) {
        return trim(line.substr(i + 2));
    }
    return line;
}

std::string normalize_section_key(const std::string& heading) {
    std::string h = to_lower(trim(heading));
    while (!h.empty() && h.front() == '#') h.erase(h.begin());
    h = trim(h);
    std::string out;
    for (char c : h) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            out.push_back(c);
        } else if (c == '_' || c == '-' || std::isspace(static_cast<unsigned char>(c))) {
            if (!out.empty() && out.back() != '_') out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

std::string escape_regex(const std::string& literal) {
    static const std::string meta = R"(\.^$|()[]{}*+?)";
    std::string escaped;
    escaped.reserve(literal.size() * 2);
    for (char c : literal) {
        if (meta.find(c) != std::string::npos) {
            escaped.push_back('\\');
        }
        escaped.push_back(c);
    }
    return escaped;
}

bool symbol_exists_in_text(const std::string& text, const std::string& symbol) {
    if (symbol.empty()) return false;
    try {
        const std::regex re("\\b" + escape_regex(symbol) + "\\b");
        return std::regex_search(text, re);
    } catch (...) {
        return false;
    }
}

bool check_new_marker(std::string& item) {
    const std::string lower = to_lower(item);
    const std::vector<std::string> markers = {"(new)", "[new]", " new"};
    for (const auto& m : markers) {
        const auto pos = lower.rfind(m);
        if (pos != std::string::npos && pos + m.size() == lower.size()) {
            item = trim(item.substr(0, pos));
            return true;
        }
    }
    return false;
}

std::optional<std::pair<std::string, std::filesystem::path>> resolve_in_workspace(
    const std::filesystem::path& workspace_root,
    const std::string& raw_path) {
    if (raw_path.empty()) return std::nullopt;
    std::filesystem::path candidate(raw_path);
    std::filesystem::path combined = candidate.is_absolute()
        ? candidate.lexically_normal()
        : (workspace_root / candidate).lexically_normal();

    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::weakly_canonical(combined, ec);
    if (ec) resolved = combined;

    std::filesystem::path rel = resolved.lexically_relative(workspace_root);
    const std::string rel_str = rel.generic_string();
    if (rel.empty() || rel_str == "." || rel_str == ".." ||
        rel_str.rfind("../", 0) == 0 || rel.is_absolute()) {
        return std::nullopt;
    }
    return std::make_pair(rel_str, resolved);
}

}  // namespace

nlohmann::json PreFilterResult::to_json() const {
    nlohmann::json cites = nlohmann::json::array();
    for (const auto& c : parsed_plan.citations) {
        cites.push_back({{"path", c.path}, {"is_new", c.is_new}, {"symbols", c.symbols}});
    }
    return nlohmann::json{
        {"passed", passed},
        {"errors", errors},
        {"allowlist", parsed_plan.allowlist},
        {"citations", cites},
        {"steps", parsed_plan.steps},
        {"acceptance_command", parsed_plan.acceptance_command},
    };
}

PlanPreFilter::PlanPreFilter(std::filesystem::path workspace_root)
    : workspace_root_(std::filesystem::weakly_canonical(workspace_root)) {}

ParsedPlan PlanPreFilter::parse(const std::string& plan_markdown) const {
    ParsedPlan plan{};
    std::istringstream iss(plan_markdown);
    std::string line;
    std::string current_section;
    bool in_code_fence = false;

    while (std::getline(iss, line)) {
        const std::string t = trim(line);
        if (t.rfind("```", 0) == 0) {
            in_code_fence = !in_code_fence;
            continue;
        }
        if (!in_code_fence && !t.empty() && t[0] == '#') {
            current_section = normalize_section_key(t);
            continue;
        }
        if (t.empty()) continue;

        if (current_section == "allowlist") {
            std::string entry = strip_bullet_prefix(t);
            (void)check_new_marker(entry);
            entry = strip_ticks_and_quotes(entry);
            if (!entry.empty()) {
                plan.allowlist.push_back(entry);
            }
        } else if (current_section == "cited_files_and_symbols") {
            std::string entry = strip_bullet_prefix(t);
            CitedReference ref{};
            ref.is_new = check_new_marker(entry);

            const auto colon = entry.find(':');
            if (colon != std::string::npos) {
                ref.path = strip_ticks_and_quotes(entry.substr(0, colon));
                std::string syms_part = trim(entry.substr(colon + 1));
                if (check_new_marker(syms_part)) {
                    ref.is_new = true;
                }
                std::istringstream sym_ss(syms_part);
                std::string tok;
                while (std::getline(sym_ss, tok, ',')) {
                    tok = strip_ticks_and_quotes(tok);
                    if (!tok.empty() && to_lower(tok) != "new") {
                        ref.symbols.push_back(tok);
                    }
                }
            } else {
                ref.path = strip_ticks_and_quotes(entry);
            }

            if (!ref.path.empty()) {
                plan.citations.push_back(std::move(ref));
            }
        } else if (current_section == "milestones_or_steps" || current_section == "steps" ||
                   current_section == "milestones") {
            std::string step = strip_bullet_prefix(t);
            if (!step.empty()) {
                plan.steps.push_back(step);
            }
        } else if (current_section == "acceptance_command") {
            std::string cmd = strip_ticks_and_quotes(strip_bullet_prefix(t));
            if (!cmd.empty() && plan.acceptance_command.empty()) {
                plan.acceptance_command = cmd;
            }
        }
    }

    return plan;
}

PreFilterResult PlanPreFilter::evaluate(const std::string& plan_markdown) const {
    PreFilterResult result{};
    result.parsed_plan = parse(plan_markdown);

    if (result.parsed_plan.allowlist.empty()) {
        result.errors.push_back("Missing or empty required section: allowlist");
    }
    if (result.parsed_plan.citations.empty()) {
        result.errors.push_back("Missing or empty required section: cited_files_and_symbols");
    }
    if (result.parsed_plan.steps.empty()) {
        result.errors.push_back("Missing or empty required section: milestones_or_steps");
    }
    if (result.parsed_plan.acceptance_command.empty()) {
        result.errors.push_back("Missing or empty required section: acceptance_command");
    }

    // Validate allowlist paths: workspace-contained, cannot touch proposal.md or plan.md
    for (auto& raw_path : result.parsed_plan.allowlist) {
        auto resolved = resolve_in_workspace(workspace_root_, raw_path);
        if (!resolved) {
            result.errors.push_back("Allowlist path escapes workspace root: " + raw_path);
            continue;
        }
        raw_path = resolved->first;
        if (raw_path == "proposal.md") {
            result.errors.push_back("Allowlist MUST NOT include protected file proposal.md");
        }
        if (raw_path == "plan.md") {
            result.errors.push_back("Allowlist MUST NOT include plan.md");
        }
        if (is_anti_self_escalation_path(raw_path, resolved->second)) {
            result.errors.push_back("Allowlist MUST NOT include protected security path: " + raw_path);
        }
    }

    // Validate cited files & word-boundary symbol existence
    for (auto& cite : result.parsed_plan.citations) {
        auto resolved = resolve_in_workspace(workspace_root_, cite.path);
        if (!resolved) {
            result.errors.push_back("Cited path escapes workspace root: " + cite.path);
            continue;
        }
        cite.path = resolved->first;
        const auto& abs_path = resolved->second;

        if (cite.is_new) {
            continue;
        }

        if (!std::filesystem::exists(abs_path) || !std::filesystem::is_regular_file(abs_path)) {
            result.errors.push_back("Cited file does not exist on disk (and not marked new): " + cite.path);
            continue;
        }

        if (!cite.symbols.empty()) {
            std::ifstream in(abs_path, std::ios::binary);
            if (!in.is_open()) {
                result.errors.push_back("Unable to open cited file for symbol check: " + cite.path);
                continue;
            }
            std::ostringstream oss;
            oss << in.rdbuf();
            const std::string content = oss.str();

            for (const auto& sym : cite.symbols) {
                if (!symbol_exists_in_text(content, sym)) {
                    result.errors.push_back("Unresolved symbol '" + sym + "' in cited file: " + cite.path);
                }
            }
        }
    }

    result.passed = result.errors.empty();
    return result;
}

}  // namespace thermal
