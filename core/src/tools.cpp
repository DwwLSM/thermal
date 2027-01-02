#include "thermal/tools.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>

#include <openssl/evp.h>

#include "thermal/user_settings.hpp"

namespace thermal {

namespace {

std::string read_entire_file(const std::filesystem::path& p, bool& ok) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) {
        ok = false;
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    ok = true;
    return oss.str();
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            if (start < text.size()) {
                std::string line = text.substr(start);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                lines.push_back(std::move(line));
            }
            break;
        }
        std::string line = text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lines;
}

bool should_skip_dir(const std::string& name) {
    return name == ".git" || name == "build" || name == "build-release" ||
           name == "node_modules" || name == "runs" || name == ".vite";
}

bool is_protected_proposal(const std::string& rel) {
    return rel == "proposal.md";
}

bool is_plan_file(const std::string& rel) {
    return rel == "plan.md";
}

std::string lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool is_path_within(const std::filesystem::path& child, const std::filesystem::path& parent) {
    if (child.empty() || parent.empty()) return false;
    std::error_code ec;
    const auto c = std::filesystem::weakly_canonical(child, ec);
    const auto p = std::filesystem::weakly_canonical(parent, ec);
    const std::string cs = lower_ascii((ec ? child : c).generic_string());
    std::string ps = lower_ascii((ec ? parent : p).generic_string());
    while (ps.size() > 1 && ps.back() == '/') ps.pop_back();
    if (cs == ps) return true;
    return cs.size() > ps.size() && cs.compare(0, ps.size(), ps) == 0 && cs[ps.size()] == '/';
}

std::regex glob_to_regex(const std::string& pattern) {
    std::string rx = "^";
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '*') {
            if (i + 1 < pattern.size() && pattern[i + 1] == '*') {
                ++i;
                if (i + 1 < pattern.size() && pattern[i + 1] == '/') {
                    ++i;
                    rx += "(?:.*/)?";
                } else {
                    rx += ".*";
                }
            } else {
                rx += "[^/]*";
            }
        } else if (c == '?') {
            rx += "[^/]";
        } else if (c == '.' || c == '+' || c == '(' || c == ')' || c == '[' || c == ']' ||
                   c == '{' || c == '}' || c == '^' || c == '$' || c == '|' || c == '\\') {
            rx.push_back('\\');
            rx.push_back(c);
        } else {
            rx.push_back(c);
        }
    }
    rx += "$";
    return std::regex(rx, std::regex::icase);
}

}  // namespace

bool is_anti_self_escalation_path(
    const std::string& norm_rel,
    const std::filesystem::path& abs_path) {
    const std::string lower = lower_ascii(norm_rel);

    // Block all .git internals (especially .git/hooks, .git/config) and .thermal internals.
    if (lower == ".git" || lower.rfind(".git/", 0) == 0 ||
        lower.find("/.git/") != std::string::npos ||
        lower == ".thermal" || lower.rfind(".thermal/", 0) == 0 ||
        lower.find("/.thermal/") != std::string::npos) {
        return true;
    }

    if (!abs_path.empty()) {
        // Block writes into host Thermal config or secret vault directories.
        const auto cfg_dir = UserSettings::default_config_path().parent_path();
        const auto vault_dir = SecretVault::default_vault_dir();
        if (is_path_within(abs_path, cfg_dir) || is_path_within(abs_path, vault_dir)) {
            return true;
        }

        // Block writes into standard host credential directories (~/.thermal, ~/.ssh, ~/.aws, ~/.gnupg).
        const char* home_raw = std::getenv("HOME");
        if (!home_raw || !*home_raw) {
            home_raw = std::getenv("USERPROFILE");
        }
        if (home_raw && *home_raw) {
            const std::filesystem::path home(home_raw);
            if (is_path_within(abs_path, home / ".thermal") ||
                is_path_within(abs_path, home / ".ssh") ||
                is_path_within(abs_path, home / ".aws") ||
                is_path_within(abs_path, home / ".gnupg")) {
                return true;
            }
        }
    }

    return false;
}

std::string sha256_hex(std::string_view data) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) {
        return {};
    }
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              EVP_DigestUpdate(ctx, data.data(), data.size()) == 1 &&
              EVP_DigestFinal_ex(ctx, digest.data(), &digest_len) == 1;
    EVP_MD_CTX_free(ctx);

    if (!ok) {
        return {};
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < digest_len; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(digest[i]);
    }
    return oss.str();
}

std::string AtomicToolRuntime::compute_unified_diff(
    const std::string& path,
    const std::string& before,
    const std::string& after) {
    if (before == after) return {};
    const auto a = split_lines(before);
    const auto b = split_lines(after);

    std::size_t prefix = 0;
    while (prefix < a.size() && prefix < b.size() && a[prefix] == b[prefix]) {
        ++prefix;
    }

    std::size_t suffix = 0;
    while (suffix + prefix < a.size() && suffix + prefix < b.size() &&
           a[a.size() - 1 - suffix] == b[b.size() - 1 - suffix]) {
        ++suffix;
    }

    const std::size_t ctx = 3;
    const std::size_t hunk_a_start = prefix > ctx ? prefix - ctx : 0;
    const std::size_t hunk_b_start = prefix > ctx ? prefix - ctx : 0;
    const std::size_t hunk_a_end = std::min(a.size(), a.size() - suffix + ctx);
    const std::size_t hunk_b_end = std::min(b.size(), b.size() - suffix + ctx);

    const std::size_t count_a = hunk_a_end - hunk_a_start;
    const std::size_t count_b = hunk_b_end - hunk_b_start;

    std::ostringstream oss;
    oss << "--- a/" << path << "\n";
    oss << "+++ b/" << path << "\n";
    oss << "@@ -" << (hunk_a_start + 1) << "," << count_a
        << " +" << (hunk_b_start + 1) << "," << count_b << " @@\n";

    for (std::size_t i = hunk_a_start; i < prefix; ++i) {
        oss << " " << a[i] << "\n";
    }
    for (std::size_t i = prefix; i < a.size() - suffix; ++i) {
        oss << "-" << a[i] << "\n";
    }
    for (std::size_t i = prefix; i < b.size() - suffix; ++i) {
        oss << "+" << b[i] << "\n";
    }
    for (std::size_t i = a.size() - suffix; i < hunk_a_end; ++i) {
        oss << " " << a[i] << "\n";
    }
    return oss.str();
}

AtomicToolRuntime::AtomicToolRuntime(
    std::filesystem::path workspace_root,
    CommandPolicyConfig command_policy,
    ICommandRunner& command_runner)
    : workspace_root_(std::filesystem::weakly_canonical(workspace_root)),
      command_policy_(std::move(command_policy)),
      command_runner_(command_runner) {}

void AtomicToolRuntime::set_secret_context(
    std::vector<std::pair<std::string, std::string>> authorized_env,
    std::shared_ptr<SecretRedactor> redactor) {
    authorized_env_ = std::move(authorized_env);
    redactor_ = std::move(redactor);
}

void AtomicToolRuntime::set_approved_allowlist(const std::vector<std::string>& allowlist) {
    approved_allowlist_.clear();
    for (const auto& entry : allowlist) {
        std::filesystem::path abs_path;
        if (auto norm = normalize_workspace_path(entry, &abs_path)) {
            if (!is_anti_self_escalation_path(*norm, abs_path)) {
                approved_allowlist_.insert(*norm);
            }
        }
    }
}

std::optional<std::string> AtomicToolRuntime::normalize_workspace_path(
    const std::string& raw_path,
    std::filesystem::path* out_abs) const {
    if (raw_path.empty()) {
        return std::nullopt;
    }

    std::filesystem::path candidate(raw_path);
    std::filesystem::path combined = candidate.is_absolute()
        ? candidate.lexically_normal()
        : (workspace_root_ / candidate).lexically_normal();

    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::weakly_canonical(combined, ec);
    if (ec) {
        resolved = combined;
    }

    std::filesystem::path rel = resolved.lexically_relative(workspace_root_);
    if (rel.empty()) {
        return std::nullopt;
    }

    std::string rel_generic = rel.generic_string();
    if (rel_generic == "." || rel_generic == ".." ||
        rel_generic.rfind("../", 0) == 0 || rel.is_absolute()) {
        return std::nullopt;
    }

    if (out_abs) {
        *out_abs = resolved;
    }
    return rel_generic;
}

ToolResult AtomicToolRuntime::read_file(const nlohmann::json& args) {
    if (!args.is_object() || !args.contains("path") || !args["path"].is_string()) {
        return ToolResult::failure("read_file requires string argument 'path'");
    }

    std::filesystem::path abs_path;
    auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_path);
    if (!norm) {
        return ToolResult::failure("Path escapes workspace root: " + args["path"].get<std::string>());
    }

    if (!std::filesystem::exists(abs_path)) {
        observations_[*norm] = FileObservation{*norm, "", false};
        return ToolResult::success(nlohmann::json{
            {"path", *norm},
            {"exists", false},
            {"content", ""},
            {"content_sha256", ""},
            {"total_lines", 0},
        });
    }

    if (std::filesystem::is_directory(abs_path)) {
        return ToolResult::failure("Path is a directory, not a file: " + *norm);
    }

    bool ok = false;
    std::string full_content = read_entire_file(abs_path, ok);
    if (!ok) {
        return ToolResult::failure("Failed to read file: " + *norm);
    }

    // Always hash the full on-disk content for read-before-edit integrity.
    const std::string hash = sha256_hex(full_content);
    observations_[*norm] = FileObservation{*norm, hash, true};

    const auto all_lines = split_lines(full_content);
    const std::size_t total_lines = all_lines.size();

    std::string returned_content = full_content;
    int start_line = 1;
    int end_line = static_cast<int>(total_lines);

    if (args.contains("start_line") || args.contains("end_line")) {
        start_line = std::max(1, args.value("start_line", 1));
        end_line = args.contains("end_line") && args["end_line"].is_number_integer()
            ? std::min<int>(static_cast<int>(total_lines), std::max(start_line, args["end_line"].get<int>()))
            : static_cast<int>(total_lines);

        std::ostringstream slice;
        for (int ln = start_line; ln <= end_line && static_cast<std::size_t>(ln) <= total_lines; ++ln) {
            slice << all_lines[static_cast<std::size_t>(ln - 1)];
            if (ln < end_line) slice << "\n";
        }
        returned_content = slice.str();
    }

    return ToolResult::success(nlohmann::json{
        {"path", *norm},
        {"exists", true},
        {"content", returned_content},
        {"content_sha256", hash},
        {"bytes", full_content.size()},
        {"total_lines", total_lines},
        {"start_line", start_line},
        {"end_line", end_line},
    });
}

ToolResult AtomicToolRuntime::list_dir(const nlohmann::json& args) {
    std::filesystem::path dir_path = workspace_root_;
    std::string rel_base = ".";
    if (args.is_object() && args.contains("path") && args["path"].is_string()) {
        const std::string raw = args["path"].get<std::string>();
        if (!raw.empty() && raw != ".") {
            std::filesystem::path abs_sub;
            auto norm = normalize_workspace_path(raw, &abs_sub);
            if (!norm) {
                return ToolResult::failure("list_dir 'path' escapes workspace root");
            }
            dir_path = abs_sub;
            rel_base = *norm;
        }
    }

    std::error_code ec;
    if (!std::filesystem::exists(dir_path, ec) || !std::filesystem::is_directory(dir_path, ec)) {
        return ToolResult::failure("Directory does not exist: " + rel_base);
    }

    struct EntryInfo {
        std::string name;
        std::string path;
        bool is_dir{false};
        std::uint64_t bytes{0};
    };
    std::vector<EntryInfo> items;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        const auto name = entry.path().filename().string();
        if (entry.is_directory(ec) && should_skip_dir(name)) {
            continue;
        }
        EntryInfo info{};
        info.name = name;
        info.path = entry.path().lexically_relative(workspace_root_).generic_string();
        info.is_dir = entry.is_directory(ec);
        if (!info.is_dir && entry.is_regular_file(ec)) {
            info.bytes = entry.file_size(ec);
        }
        items.push_back(std::move(info));
    }

    std::sort(items.begin(), items.end(), [](const EntryInfo& a, const EntryInfo& b) {
        if (a.is_dir != b.is_dir) return a.is_dir > b.is_dir;
        return a.name < b.name;
    });

    nlohmann::json arr = nlohmann::json::array();
    for (const auto& item : items) {
        arr.push_back({
            {"name", item.name},
            {"path", item.path},
            {"type", item.is_dir ? "dir" : "file"},
            {"bytes", item.bytes},
        });
    }
    return ToolResult::success(nlohmann::json{
        {"path", rel_base},
        {"entries", std::move(arr)},
        {"count", items.size()},
    });
}

ToolResult AtomicToolRuntime::glob_files(const nlohmann::json& args) {
    if (!args.is_object() || !args.contains("pattern") || !args["pattern"].is_string()) {
        return ToolResult::failure("glob requires string argument 'pattern'");
    }
    const std::string pattern = args["pattern"].get<std::string>();
    if (pattern.empty()) {
        return ToolResult::failure("glob 'pattern' must be non-empty");
    }

    const std::size_t max_results = std::min<std::size_t>(
        args.value("max_results", std::size_t{100}), std::size_t{300});

    std::regex rx;
    try {
        rx = glob_to_regex(pattern);
    } catch (const std::exception& ex) {
        return ToolResult::failure(std::string("Invalid glob pattern: ") + ex.what());
    }

    nlohmann::json files = nlohmann::json::array();
    bool truncated = false;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(workspace_root_, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_directory(ec)) {
            if (should_skip_dir(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(ec)) continue;

        const std::string rel = entry.path().lexically_relative(workspace_root_).generic_string();
        if (std::regex_match(rel, rx)) {
            if (files.size() >= max_results) {
                truncated = true;
                break;
            }
            files.push_back(rel);
        }
    }

    return ToolResult::success(nlohmann::json{
        {"pattern", pattern},
        {"files", std::move(files)},
        {"truncated", truncated},
    });
}

ToolResult AtomicToolRuntime::search_repo(const nlohmann::json& args) {
    if (!args.is_object() || !args.contains("query") || !args["query"].is_string()) {
        return ToolResult::failure("search_repo requires string argument 'query'");
    }
    const std::string query = args["query"].get<std::string>();
    if (query.empty()) {
        return ToolResult::failure("search_repo 'query' must be non-empty");
    }

    const std::size_t max_results = std::min<std::size_t>(
        args.value("max_results", std::size_t{50}), std::size_t{200});
    const std::size_t max_bytes = std::min<std::size_t>(
        args.value("max_bytes", std::size_t{16384}), std::size_t{65536});

    std::filesystem::path search_root = workspace_root_;
    if (args.contains("path") && args["path"].is_string() && !args["path"].get<std::string>().empty()) {
        std::filesystem::path abs_sub;
        auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_sub);
        if (!norm) {
            return ToolResult::failure("search_repo 'path' escapes workspace root");
        }
        search_root = abs_sub;
    }

    nlohmann::json matches = nlohmann::json::array();
    std::size_t total_bytes = 0;
    bool truncated = false;

    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(search_root, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_directory(ec)) {
            if (should_skip_dir(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }

        const auto rel = entry.path().lexically_relative(workspace_root_).generic_string();
        std::ifstream in(entry.path());
        if (!in.is_open()) {
            continue;
        }

        std::string line;
        std::size_t line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            if (line.find(query) != std::string::npos) {
                if (matches.size() >= max_results) {
                    truncated = true;
                    break;
                }
                if (line.size() > 300) {
                    line.resize(300);
                }
                const std::size_t added = rel.size() + line.size() + 32;
                if (total_bytes + added > max_bytes) {
                    truncated = true;
                    break;
                }
                total_bytes += added;
                matches.push_back(nlohmann::json{
                    {"path", rel},
                    {"line", line_no},
                    {"text", line},
                });
            }
        }
        if (truncated) {
            break;
        }
    }

    return ToolResult::success(nlohmann::json{
        {"query", query},
        {"matches", matches},
        {"count", matches.size()},
        {"truncated", truncated},
    });
}

ToolResult AtomicToolRuntime::run_cmd_planning(
    const PhaseToken<phase::Planning>& token,
    const nlohmann::json& args) {
    (void)token;
    return run_cmd_impl(args, command_policy_.planning_read_only_allowlist, true);
}

ToolResult AtomicToolRuntime::run_cmd_impl(
    const nlohmann::json& args,
    const std::vector<std::string>& allowlist,
    bool read_only) {
    if (!args.is_object() || !args.contains("command") || !args["command"].is_string()) {
        return ToolResult::failure("run_cmd requires string argument 'command'");
    }

    CommandRequest req{};
    req.command = args["command"].get<std::string>();
    req.working_dir = workspace_root_;
    if (args.contains("cwd") && args["cwd"].is_string() && !args["cwd"].get<std::string>().empty()) {
        std::filesystem::path abs_cwd;
        auto norm = normalize_workspace_path(args["cwd"].get<std::string>(), &abs_cwd);
        if (!norm) {
            return ToolResult::failure("run_cmd 'cwd' escapes workspace root");
        }
        req.working_dir = abs_cwd;
    }
    req.timeout = std::chrono::milliseconds(
        args.value("timeout_ms", command_policy_.default_timeout_ms));
    req.max_output_bytes = command_policy_.max_output_bytes;
    req.read_only_phase = read_only;
    req.scrub_env = true;
    req.extra_env = authorized_env_;
    req.cancel_flag = cancel_flag_;

    SandboxPolicy pol{};
    pol.mode = read_only ? ExecutionMode::ReadOnly : command_policy_.execution_mode;
    pol.strict_mode = command_policy_.strict_mode;
    pol.allow_network = command_policy_.allow_network;
    pol.deny_patterns = command_policy_.deny_patterns;
    pol.ask_patterns = command_policy_.ask_patterns;
    pol.allow_patterns = allowlist;
    req.policy_override = pol;

    const auto res = command_runner_.run(req, allowlist);
    auto redact = [&](const std::string& s) -> std::string {
        return (redactor_ && !redactor_->empty()) ? redactor_->redact_string(s) : s;
    };

    if (!res.allowed) {
        return ToolResult::failure(redact(res.rejection_reason));
    }

    return ToolResult::success(nlohmann::json{
        {"command", redact(req.command)},
        {"exit_code", res.exit_code},
        {"timed_out", res.timed_out},
        {"cancelled", res.cancelled},
        {"output_truncated", res.output_truncated},
        {"isolation_level", std::string(to_string(res.isolation_level))},
        {"sandbox_backend", res.sandbox_backend},
        {"stdout", redact(res.stdout_text)},
        {"stderr", redact(res.stderr_text)},
        {"duration_ms", res.duration_ms},
    });
}

ToolResult AtomicToolRuntime::write_plan_file(const std::string& content) {
    const std::filesystem::path plan_path = workspace_root_ / "plan.md";
    std::ofstream out(plan_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return ToolResult::failure("Failed to write plan.md");
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();

    const std::string hash = sha256_hex(content);
    observations_["plan.md"] = FileObservation{"plan.md", hash, true};
    return ToolResult::success(nlohmann::json{
        {"path", "plan.md"},
        {"bytes", content.size()},
        {"content_sha256", hash},
    });
}

std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> AtomicToolRuntime::draft_plan(
    PhaseToken<phase::Planning>&& token,
    const nlohmann::json& args) {
    return invoke_draft_plan(std::move(token), args, [this](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string() ||
            a["content"].get<std::string>().empty()) {
            return ToolResult::failure("draft_plan requires non-empty string argument 'content'");
        }
        return write_plan_file(a["content"].get<std::string>());
    });
}

ToolResult AtomicToolRuntime::edit_file_impl(const nlohmann::json& args, TierKind tier) {
    if (!args.is_object() || !args.contains("path") || !args["path"].is_string()) {
        return ToolResult::failure("edit_file requires string argument 'path'");
    }

    std::filesystem::path abs_path;
    auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_path);
    if (!norm) {
        return ToolResult::failure("edit_file path escapes workspace root: " +
                                   args["path"].get<std::string>());
    }

    // Hard gate 0: Execution mode read-only blocks all file writes.
    if (command_policy_.execution_mode == ExecutionMode::ReadOnly) {
        return ToolResult::failure("Execution mode 'read-only' forbids file writes via edit_file");
    }

    // Hard gate 0b: Anti-self-escalation path guard (.git/hooks, .git/*, .thermal/*, host config/vault).
    if (is_anti_self_escalation_path(*norm, abs_path)) {
        return ToolResult::failure(
            "Anti-self-escalation guard blocked write to protected security path: " + *norm);
    }

    // Hard gate 1: Physically reject edits to proposal.md.
    if (is_protected_proposal(*norm)) {
        return ToolResult::failure("Protected intent file proposal.md cannot be modified by edit_file");
    }

    // Hard gate 2: Physically reject edits to plan.md during Executing
    // (L1 may never edit plan.md; L2 must use update_plan to trigger PreFilterCheck -> IntentAudit).
    if (is_plan_file(*norm)) {
        if (tier == TierKind::L1) {
            return ToolResult::failure("Tier L1 is physically forbidden from modifying plan.md");
        }
        return ToolResult::failure("Use update_plan (not edit_file) to modify plan.md so verification resets");
    }

    // Hard gate 3: Diff-path allowlist from approved plan.md.
    if (approved_allowlist_.find(*norm) == approved_allowlist_.end()) {
        return ToolResult::failure("Path not in approved plan.md allowlist: " + *norm);
    }

    // Hard gate 4: Read-before-edit observation map + hash verification.
    auto obs_it = observations_.find(*norm);
    if (obs_it == observations_.end()) {
        return ToolResult::failure("Read-before-edit gate: must call read_file on '" + *norm + "' first");
    }

    const FileObservation& obs = obs_it->second;
    const bool currently_exists = std::filesystem::exists(abs_path);
    std::string current_content;

    if (obs.exists) {
        if (!currently_exists) {
            return ToolResult::failure("Observed file disappeared on disk before edit: " + *norm);
        }
        bool ok = false;
        current_content = read_entire_file(abs_path, ok);
        if (!ok) {
            return ToolResult::failure("Failed to re-read file for hash verification: " + *norm);
        }
        if (sha256_hex(current_content) != obs.content_sha256) {
            return ToolResult::failure("Read-before-edit hash mismatch (stale observation) for: " + *norm);
        }
    } else {
        if (currently_exists) {
            return ToolResult::failure("File was observed absent but now exists on disk: " + *norm);
        }
    }

    std::string next_content;
    if (args.contains("old_text") && args.contains("new_text") &&
        args["old_text"].is_string() && args["new_text"].is_string()) {
        if (!obs.exists) {
            return ToolResult::failure("Cannot apply old_text/new_text patch to non-existent file: " + *norm);
        }
        const std::string old_text = args["old_text"].get<std::string>();
        const std::string new_text = args["new_text"].get<std::string>();
        const std::size_t pos = current_content.find(old_text);
        if (pos == std::string::npos) {
            return ToolResult::failure("old_text not found in file: " + *norm);
        }
        next_content = current_content;
        next_content.replace(pos, old_text.size(), new_text);
    } else if (args.contains("content") && args["content"].is_string()) {
        next_content = args["content"].get<std::string>();
    } else {
        return ToolResult::failure("edit_file requires either ('old_text' and 'new_text') or 'content'");
    }

    if (abs_path.has_parent_path()) {
        std::filesystem::create_directories(abs_path.parent_path());
    }

    std::ofstream out(abs_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return ToolResult::failure("Failed to write file: " + *norm);
    }
    out.write(next_content.data(), static_cast<std::streamsize>(next_content.size()));
    out.flush();

    const bool was_created = !obs.exists;
    const std::string new_hash = sha256_hex(next_content);
    const std::string diff = compute_unified_diff(*norm, current_content, next_content);
    observations_[*norm] = FileObservation{*norm, new_hash, true};

    return ToolResult::success(nlohmann::json{
        {"path", *norm},
        {"bytes", next_content.size()},
        {"content_sha256", new_hash},
        {"created", was_created},
        {"diff", diff},
    });
}

std::pair<ToolResult, PhaseToken<phase::Escalated>> AtomicToolRuntime::escalate(
    PhaseToken<phase::Executing<TierL1>>&& token,
    const nlohmann::json& args) {
    return invoke_escalate(std::move(token), args, [](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() ||
            !a.contains("observed_facts") || !a["observed_facts"].is_array() || a["observed_facts"].empty() ||
            !a.contains("conflict_point") || !a["conflict_point"].is_string() ||
            a["conflict_point"].get<std::string>().empty() ||
            !a.contains("blocker") || !a["blocker"].is_string() ||
            a["blocker"].get<std::string>().empty()) {
            return ToolResult::failure(
                "escalate requires non-empty observed_facts[], conflict_point, and blocker");
        }
        EscalationReport report{};
        for (const auto& f : a["observed_facts"]) {
            if (f.is_string()) {
                report.observed_facts.push_back(f.get<std::string>());
            }
        }
        if (report.observed_facts.empty()) {
            return ToolResult::failure("escalate observed_facts must contain string items");
        }
        report.conflict_point = a["conflict_point"].get<std::string>();
        report.blocker = a["blocker"].get<std::string>();
        return ToolResult::success(report.to_json());
    });
}

std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> AtomicToolRuntime::update_plan(
    PhaseToken<phase::Executing<TierL2>>&& token,
    const nlohmann::json& args) {
    return invoke_update_plan(std::move(token), args, [this](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string() ||
            a["content"].get<std::string>().empty()) {
            return ToolResult::failure("update_plan requires non-empty string 'content'");
        }
        if (!a.contains("citations") || !a["citations"].is_array() || a["citations"].empty()) {
            return ToolResult::failure("update_plan requires non-empty grounded 'citations' array");
        }
        auto res = write_plan_file(a["content"].get<std::string>());
        if (res.ok) {
            res.data["citations"] = a["citations"];
        }
        return res;
    });
}

ToolDispatchTable<TierL1> AtomicToolRuntime::make_l1_dispatch(
    const PhaseToken<phase::Executing<TierL1>>& token) {
    ToolDispatchTable<TierL1> table{};
    table.read_file = [this](const nlohmann::json& a) { return read_file(a); };
    table.search_repo = [this](const nlohmann::json& a) { return search_repo(a); };
    table.edit_file = [this, &token](const nlohmann::json& a) { return edit_file(token, a); };
    table.run_cmd = [this, &token](const nlohmann::json& a) { return run_cmd_executing(token, a); };
    table.escalate = [](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("conflict_point")) {
            return ToolResult::failure("escalate payload incomplete");
        }
        return ToolResult::success(a);
    };
    return table;
}

ToolDispatchTable<TierL2> AtomicToolRuntime::make_l2_dispatch(
    const PhaseToken<phase::Executing<TierL2>>& token) {
    ToolDispatchTable<TierL2> table{};
    table.read_file = [this](const nlohmann::json& a) { return read_file(a); };
    table.search_repo = [this](const nlohmann::json& a) { return search_repo(a); };
    table.edit_file = [this, &token](const nlohmann::json& a) { return edit_file(token, a); };
    table.run_cmd = [this, &token](const nlohmann::json& a) { return run_cmd_executing(token, a); };
    table.update_plan = [this](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string()) {
            return ToolResult::failure("update_plan requires string 'content'");
        }
        return write_plan_file(a["content"].get<std::string>());
    };
    table.expand_allowlist = [this](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("paths") || !a["paths"].is_array()) {
            return ToolResult::failure("expand_allowlist requires 'paths' array");
        }
        std::vector<std::string> next(approved_allowlist_.begin(), approved_allowlist_.end());
        for (const auto& p : a["paths"]) {
            if (p.is_string()) {
                next.push_back(p.get<std::string>());
            }
        }
        set_approved_allowlist(next);
        return ToolResult::success(nlohmann::json{{"allowlist_size", approved_allowlist_.size()}});
    };
    return table;
}

}  // namespace thermal
