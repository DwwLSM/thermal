#include "thermal/sandbox.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

namespace thermal {

namespace {

std::string trim_copy(std::string_view sv) {
    std::size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    std::size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::string to_lower_copy(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool contains_forbidden_shell_meta(std::string_view cmd, std::string& reason) {
    bool in_single = false;
    bool in_double = false;
    for (std::size_t i = 0; i < cmd.size(); ++i) {
        const char ch = cmd[i];
        if (ch == '\n' || ch == '\r' || ch == '\0' || ch == '`') {
            reason = std::string("Forbidden shell metacharacter '") +
                     (ch == '\n' ? "\\n" : (ch == '\r' ? "\\r" : std::string(1, ch))) + "'";
            return true;
        }
        if (ch == '$' && i + 1 < cmd.size() && (cmd[i + 1] == '(' || cmd[i + 1] == '{')) {
            reason = "Forbidden shell expansion sequence";
            return true;
        }
        // Close Windows cmd.exe bypasses: ^ escape and %VAR% expansion.
        if (ch == '^') {
            reason = "Forbidden Windows shell escape character '^'";
            return true;
        }
        if (ch == '%') {
            const auto next_pct = cmd.find('%', i + 1);
            if (next_pct != std::string_view::npos && next_pct > i + 1) {
                bool env_like = true;
                for (std::size_t j = i + 1; j < next_pct; ++j) {
                    const unsigned char c = static_cast<unsigned char>(cmd[j]);
                    if (!(std::isalnum(c) || c == '_' || c == '~' || c == ':')) {
                        env_like = false;
                        break;
                    }
                }
                if (env_like) {
                    reason = "Forbidden Windows environment variable expansion '%VAR%'";
                    return true;
                }
            }
        }

        if (in_single) {
            if (ch == '\'') in_single = false;
            continue;
        }
        if (in_double) {
            if (ch == '\\' && i + 1 < cmd.size()) {
                ++i;
                continue;
            }
            if (ch == '"') in_double = false;
            continue;
        }

        if (ch == '\'') {
            in_single = true;
            continue;
        }
        if (ch == '"') {
            in_double = true;
            continue;
        }

        // Unquoted command chaining, pipes, and redirections are always blocked.
        if (ch == ';' || ch == '|' || ch == '&' || ch == '>' || ch == '<') {
            reason = std::string("Forbidden shell metacharacter '") + std::string(1, ch) + "'";
            return true;
        }
    }
    return false;
}

bool matches_prefix_rule(const std::string& trimmed_cmd, const std::string& rule_raw) {
    const std::string rule = trim_copy(rule_raw);
    if (rule.empty()) {
        return false;
    }
    if (rule == "*") {
        return true;
    }
    if (trimmed_cmd == rule) {
        return true;
    }
    if (trimmed_cmd.size() > rule.size() &&
        trimmed_cmd.compare(0, rule.size(), rule) == 0) {
        const char next = trimmed_cmd[rule.size()];
        return std::isspace(static_cast<unsigned char>(next)) != 0;
    }
    return false;
}

bool is_network_command(const std::vector<std::string>& argv) {
    if (argv.empty()) return false;
    std::string bin = to_lower_copy(std::filesystem::path(argv[0]).filename().string());
    if (bin.size() > 4 && bin.substr(bin.size() - 4) == ".exe") {
        bin.resize(bin.size() - 4);
    }
    static const std::array<std::string_view, 11> kNetBins = {
        "curl", "wget", "ssh", "scp", "sftp", "nc", "ncat", "netcat", "telnet", "ftp", "ping",
    };
    for (const auto b : kNetBins) {
        if (bin == b) return true;
    }
    if (bin == "git" && argv.size() >= 2) {
        const std::string sub = to_lower_copy(argv[1]);
        if (sub == "push" || sub == "pull" || sub == "fetch" || sub == "clone" || sub == "ls-remote") {
            return true;
        }
    }
    if ((bin == "npm" || bin == "pnpm" || bin == "pip" || bin == "pip3") && argv.size() >= 2) {
        const std::string sub = to_lower_copy(argv[1]);
        if (sub == "publish" || sub == "install" || sub == "add" || sub == "login") {
            return true;
        }
    }
    return false;
}

bool is_read_only_safe_command(const std::vector<std::string>& argv) {
    if (argv.empty()) return false;
    std::string bin = to_lower_copy(std::filesystem::path(argv[0]).filename().string());
    if (bin.size() > 4 && bin.substr(bin.size() - 4) == ".exe") {
        bin.resize(bin.size() - 4);
    }
    if (bin == "git" && argv.size() >= 2) {
        const std::string sub = to_lower_copy(argv[1]);
        return sub == "status" || sub == "diff" || sub == "log" || sub == "show" ||
               sub == "rev-parse" || sub == "branch" || sub == "--version";
    }
    if (bin == "cmake" && argv.size() >= 2) {
        return argv[1] == "--version";
    }
    if (bin == "ctest" && argv.size() >= 2) {
        return argv[1] == "--show-only" || argv[1] == "--version" || argv[1] == "-N";
    }
    if (bin == "ls" || bin == "dir" || bin == "pwd" || bin == "whoami" || bin == "cat") {
        return true;
    }
    return false;
}

void append_capped(std::string& dst, const char* data, std::size_t len, std::size_t cap, bool& truncated) {
    if (dst.size() >= cap) {
        truncated = true;
        return;
    }
    const std::size_t remaining = cap - dst.size();
    if (len > remaining) {
        dst.append(data, remaining);
        truncated = true;
    } else {
        dst.append(data, len);
    }
}

std::string get_host_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
}

std::vector<std::pair<std::string, std::string>> build_scrubbed_env(
    const std::vector<std::pair<std::string, std::string>>& extra_env) {
    // Minimal OS baseline only — unrelated host secrets are stripped.
    static const std::array<const char*, 14> kBaselineKeys = {
        "PATH",
        "HOME",
        "USERPROFILE",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "TERM",
    };

    struct CaseInsensitiveLess {
        bool operator()(const std::string& a, const std::string& b) const {
            return to_lower_copy(a) < to_lower_copy(b);
        }
    };

    std::map<std::string, std::string, CaseInsensitiveLess> env_map;
    for (const char* key : kBaselineKeys) {
        const std::string val = get_host_env(key);
        if (!val.empty()) {
            env_map[key] = val;
        }
    }
    // Inject explicitly authorized session secrets / overrides.
    for (const auto& [k, v] : extra_env) {
        if (!k.empty()) {
            env_map[k] = v;
        }
    }

    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(env_map.size());
    for (auto& kv : env_map) {
        out.emplace_back(kv.first, kv.second);
    }
    return out;
}

#ifdef _WIN32

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

// Standard Win32 CommandLineToArgvW-compatible argument quoting.
std::wstring quote_win32_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out = L"\"";
    for (auto it = arg.begin();; ++it) {
        std::size_t backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(backslashes * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

std::wstring build_win32_command_line(const std::vector<std::string>& argv) {
    std::wstring line;
    for (std::size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) line.push_back(L' ');
        line += quote_win32_arg(utf8_to_wide(argv[i]));
    }
    return line;
}

std::wstring build_win32_env_block(const std::vector<std::pair<std::string, std::string>>& env) {
    std::wstring block;
    for (const auto& [k, v] : env) {
        block += utf8_to_wide(k);
        block.push_back(L'=');
        block += utf8_to_wide(v);
        block.push_back(L'\0');
    }
    if (block.empty()) {
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

std::wstring resolve_win32_executable(const std::string& bin, const std::wstring& search_path) {
    const std::wstring wbin = utf8_to_wide(bin);
    if (wbin.empty()) return {};

    const wchar_t* path_ptr = search_path.empty() ? nullptr : search_path.c_str();
    std::array<wchar_t, 4096> resolved{};

    // Prefer native .exe first (direct spawn, zero cmd.exe).
    if (SearchPathW(path_ptr, wbin.c_str(), L".exe", static_cast<DWORD>(resolved.size()),
                    resolved.data(), nullptr) > 0) {
        return std::wstring(resolved.data());
    }
    if (SearchPathW(path_ptr, wbin.c_str(), nullptr, static_cast<DWORD>(resolved.size()),
                    resolved.data(), nullptr) > 0) {
        return std::wstring(resolved.data());
    }
    if (SearchPathW(path_ptr, wbin.c_str(), L".cmd", static_cast<DWORD>(resolved.size()),
                    resolved.data(), nullptr) > 0) {
        return std::wstring(resolved.data());
    }
    if (SearchPathW(path_ptr, wbin.c_str(), L".bat", static_cast<DWORD>(resolved.size()),
                    resolved.data(), nullptr) > 0) {
        return std::wstring(resolved.data());
    }
    return {};
}

bool ends_with_ci(const std::wstring& s, const std::wstring& suffix) {
    if (s.size() < suffix.size()) return false;
    const std::size_t off = s.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (towlower(s[off + i]) != towlower(suffix[i])) return false;
    }
    return true;
}

bool can_create_restricted_token() {
    HANDLE self_tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(),
                          TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_QUERY,
                          &self_tok)) {
        return false;
    }
    HANDLE restricted = nullptr;
    const BOOL ok = CreateRestrictedToken(
        self_tok, DISABLE_MAX_PRIVILEGE, 0, nullptr, 0, nullptr, 0, nullptr, &restricted);
    if (restricted) CloseHandle(restricted);
    CloseHandle(self_tok);
    return ok != FALSE;
}

#else

bool is_executable_in_path(const std::string& bin) {
    if (bin.find('/') != std::string::npos) {
        return access(bin.c_str(), X_OK) == 0;
    }
    const std::string path_env = get_host_env("PATH");
    std::istringstream iss(path_env);
    std::string dir;
    while (std::getline(iss, dir, ':')) {
        if (dir.empty()) continue;
        const std::string candidate = dir + "/" + bin;
        if (access(candidate.c_str(), X_OK) == 0) {
            return true;
        }
    }
    return false;
}

#ifdef __linux__
bool probe_linux_landlock() {
#ifdef SYS_landlock_create_ruleset
    // LANDLOCK_CREATE_RULESET_VERSION == 1U << 0
    long abi = syscall(SYS_landlock_create_ruleset, nullptr, 0, 1U);
    return abi >= 1;
#else
    return false;
#endif
}
#endif

#endif

std::mutex& default_policy_mutex() {
    static std::mutex mu;
    return mu;
}

SandboxPolicy& global_default_policy() {
    static SandboxPolicy pol{};
    return pol;
}

}  // namespace

std::string_view to_string(ExecutionMode mode) noexcept {
    switch (mode) {
        case ExecutionMode::ReadOnly: return "read-only";
        case ExecutionMode::WorkspaceWrite: return "workspace-write";
        case ExecutionMode::DangerFullAccess: return "danger-full-access";
    }
    return "workspace-write";
}

ExecutionMode parse_execution_mode(std::string_view value) noexcept {
    const std::string lower = to_lower_copy(value);
    if (lower == "read-only" || lower == "readonly" || lower == "read_only") {
        return ExecutionMode::ReadOnly;
    }
    if (lower == "danger-full-access" || lower == "danger_full_access" || lower == "full") {
        return ExecutionMode::DangerFullAccess;
    }
    return ExecutionMode::WorkspaceWrite;
}

std::string_view to_string(IsolationLevel level) noexcept {
    switch (level) {
        case IsolationLevel::Full: return "full";
        case IsolationLevel::Partial: return "partial";
        case IsolationLevel::None: return "none";
    }
    return "none";
}

std::string_view to_string(PolicyDecision decision) noexcept {
    switch (decision) {
        case PolicyDecision::Allow: return "allow";
        case PolicyDecision::Ask: return "ask";
        case PolicyDecision::Deny: return "deny";
    }
    return "deny";
}

nlohmann::json SandboxCapabilities::to_json() const {
    return nlohmann::json{
        {"level", std::string(to_string(level))},
        {"backend", backend},
        {"os", os},
        {"process_tree_kill", process_tree_kill},
        {"env_scrubbing", env_scrubbing},
        {"network_isolated", network_isolated},
        {"filesystem_confined", filesystem_confined},
        {"detail", detail},
    };
}

nlohmann::json PolicyEvaluation::to_json() const {
    return nlohmann::json{
        {"decision", std::string(to_string(decision))},
        {"reason", reason},
        {"matched_rule", matched_rule},
    };
}

SandboxCapabilities probe_os_sandbox_capabilities() {
    SandboxCapabilities caps{};
    caps.env_scrubbing = true;

#ifdef _WIN32
    caps.os = "windows";
    HANDLE test_job = CreateJobObjectW(nullptr, nullptr);
    const bool has_job = test_job != nullptr;
    if (test_job) CloseHandle(test_job);
    const bool has_restricted = can_create_restricted_token();

    caps.process_tree_kill = has_job;
    caps.network_isolated = false;
    caps.filesystem_confined = false;
    if (has_job && has_restricted) {
        caps.level = IsolationLevel::Partial;
        caps.backend = "windows-job+restricted-token";
        caps.detail = "Win32 Job Object process-tree kill + restricted token + direct CreateProcessW argv + scrubbed env (no kernel network/FS namespace)";
    } else if (has_job) {
        caps.level = IsolationLevel::Partial;
        caps.backend = "windows-job-object";
        caps.detail = "Win32 Job Object process-tree kill + direct CreateProcessW argv + scrubbed env";
    } else {
        caps.level = IsolationLevel::None;
        caps.backend = "none";
        caps.detail = "Win32 Job Object unavailable";
    }
#elif defined(__APPLE__)
    caps.os = "macos";
    caps.process_tree_kill = true;
    const bool has_seatbelt = access("/usr/bin/sandbox-exec", X_OK) == 0;
    if (has_seatbelt) {
        caps.level = IsolationLevel::Full;
        caps.backend = "macos-seatbelt";
        caps.network_isolated = true;
        caps.filesystem_confined = true;
        caps.detail = "macOS Seatbelt (sandbox-exec) filesystem/network confinement + POSIX PGID teardown + scrubbed env";
    } else {
        caps.level = IsolationLevel::Partial;
        caps.backend = "macos-pgid";
        caps.network_isolated = false;
        caps.filesystem_confined = false;
        caps.detail = "POSIX PGID process-tree kill + direct execvp + scrubbed env (sandbox-exec unavailable)";
    }
#else
    caps.os = "linux";
    caps.process_tree_kill = true;
    const bool has_bwrap = is_executable_in_path("bwrap");
    const bool has_landlock = probe_linux_landlock();
    if (has_bwrap) {
        caps.level = IsolationLevel::Full;
        caps.backend = has_landlock ? "linux-bwrap+landlock" : "linux-bwrap";
        caps.network_isolated = true;
        caps.filesystem_confined = true;
        caps.detail = "Linux bubblewrap (bwrap) mount/network isolation + POSIX PGID teardown + scrubbed env";
    } else if (has_landlock) {
        caps.level = IsolationLevel::Partial;
        caps.backend = "linux-landlock+pgid";
        caps.network_isolated = false;
        caps.filesystem_confined = true;
        caps.detail = "Linux Landlock ABI available + POSIX PGID teardown + scrubbed env (install bwrap for full namespace isolation)";
    } else {
        caps.level = IsolationLevel::Partial;
        caps.backend = "linux-pgid";
        caps.network_isolated = false;
        caps.filesystem_confined = false;
        caps.detail = "POSIX PGID process-tree kill + direct execvp + scrubbed env (bwrap unavailable)";
    }
#endif

    return caps;
}

bool parse_safe_argv(
    std::string_view command,
    std::vector<std::string>& out_argv,
    std::string& out_error) {
    out_argv.clear();
    out_error.clear();

    const std::string trimmed = trim_copy(command);
    if (trimmed.empty()) {
        out_error = "Command is empty";
        return false;
    }

    if (contains_forbidden_shell_meta(trimmed, out_error)) {
        return false;
    }

    std::string current;
    bool in_single = false;
    bool in_double = false;
    bool token_started = false;

    for (std::size_t i = 0; i < trimmed.size(); ++i) {
        const char ch = trimmed[i];
        if (in_single) {
            if (ch == '\'') {
                in_single = false;
            } else {
                current.push_back(ch);
            }
            continue;
        }
        if (in_double) {
            if (ch == '"') {
                in_double = false;
            } else if (ch == '\\' && i + 1 < trimmed.size() &&
                       (trimmed[i + 1] == '"' || trimmed[i + 1] == '\\')) {
                current.push_back(trimmed[++i]);
            } else {
                current.push_back(ch);
            }
            continue;
        }

        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (token_started) {
                out_argv.push_back(std::move(current));
                current.clear();
                token_started = false;
            }
        } else if (ch == '\'') {
            in_single = true;
            token_started = true;
        } else if (ch == '"') {
            in_double = true;
            token_started = true;
        } else {
            current.push_back(ch);
            token_started = true;
        }
    }

    if (in_single || in_double) {
        out_error = "Unbalanced quote in command";
        out_argv.clear();
        return false;
    }
    if (token_started) {
        out_argv.push_back(std::move(current));
    }
    if (out_argv.empty()) {
        out_error = "Command produced empty argv";
        return false;
    }
    return true;
}

AllowlistSandbox::AllowlistSandbox()
    : capabilities_(probe_os_sandbox_capabilities()) {}

AllowlistSandbox::AllowlistSandbox(SandboxCapabilities forced_capabilities)
    : capabilities_(std::move(forced_capabilities)) {}

void AllowlistSandbox::set_default_policy(const SandboxPolicy& policy) {
    std::lock_guard<std::mutex> lock(default_policy_mutex());
    global_default_policy() = policy;
}

SandboxPolicy AllowlistSandbox::default_policy() {
    std::lock_guard<std::mutex> lock(default_policy_mutex());
    return global_default_policy();
}

PolicyEvaluation AllowlistSandbox::evaluate_policy(
    const std::string& command,
    const SandboxPolicy& policy) const {
    PolicyEvaluation ev{};
    const std::string trimmed = trim_copy(command);
    if (trimmed.empty()) {
        ev.decision = PolicyDecision::Deny;
        ev.reason = "Empty command denied";
        return ev;
    }

    std::vector<std::string> argv;
    std::string parse_err;
    if (!parse_safe_argv(trimmed, argv, parse_err)) {
        ev.decision = PolicyDecision::Deny;
        ev.reason = "Command rejected by shell-hardening gate: " + parse_err;
        return ev;
    }

    // Strict Mode (Antigravity-style): hard-block execution whenever OS-level isolation is unavailable.
    if (policy.strict_mode && capabilities_.level == IsolationLevel::None) {
        ev.decision = PolicyDecision::Deny;
        ev.reason = "Strict Mode blocked command execution: OS-level sandbox unavailable (" +
                    capabilities_.detail + ")";
        ev.matched_rule = "strict_mode";
        return ev;
    }

    // Precedence 1: Explicit DENY always wins over Ask and Allow.
    for (const auto& rule : policy.deny_patterns) {
        if (matches_prefix_rule(trimmed, rule)) {
            ev.decision = PolicyDecision::Deny;
            ev.reason = "Command matched explicit deny rule: " + rule;
            ev.matched_rule = rule;
            return ev;
        }
    }

    // Mode guard: read-only mode blocks all mutating / non-read-only commands.
    if (policy.mode == ExecutionMode::ReadOnly && !is_read_only_safe_command(argv)) {
        ev.decision = PolicyDecision::Deny;
        ev.reason = "Execution mode 'read-only' blocks potentially mutating command: " + argv[0];
        ev.matched_rule = "mode:read-only";
        return ev;
    }

    // Mode guard: workspace-write denies network commands unless explicitly approved.
    if (policy.mode == ExecutionMode::WorkspaceWrite && !policy.allow_network &&
        is_network_command(argv)) {
        ev.decision = PolicyDecision::Ask;
        ev.reason = "Network command requires explicit approval in workspace-write mode: " + trimmed;
        ev.matched_rule = "mode:workspace-write:network";
        return ev;
    }

    // Precedence 2: Explicit ASK beats Allow.
    for (const auto& rule : policy.ask_patterns) {
        if (matches_prefix_rule(trimmed, rule)) {
            ev.decision = PolicyDecision::Ask;
            ev.reason = "Command matched explicit ask rule: " + rule;
            ev.matched_rule = rule;
            return ev;
        }
    }

    // Precedence 3: Explicit ALLOW.
    if (policy.mode == ExecutionMode::DangerFullAccess && policy.allow_patterns.empty()) {
        ev.decision = PolicyDecision::Allow;
        ev.reason = "Allowed under danger-full-access mode";
        ev.matched_rule = "mode:danger-full-access";
        return ev;
    }

    for (const auto& rule : policy.allow_patterns) {
        if (matches_prefix_rule(trimmed, rule)) {
            ev.decision = PolicyDecision::Allow;
            ev.reason = "Allowed by rule: " + rule;
            ev.matched_rule = rule;
            return ev;
        }
    }

    ev.decision = PolicyDecision::Deny;
    ev.reason = "Command rejected by allowlist policy (fail-closed): " + trimmed;
    return ev;
}

bool AllowlistSandbox::is_command_allowed(
    const std::string& command,
    const std::vector<std::string>& allowlist) const {
    SandboxPolicy pol{};
    pol.mode = ExecutionMode::WorkspaceWrite;
    pol.allow_patterns = allowlist;
    const auto ev = evaluate_policy(command, pol);
    return ev.decision == PolicyDecision::Allow;
}

CommandResult LocalCommandRunner::run(
    const CommandRequest& request,
    const std::vector<std::string>& allowlist) {
    CommandResult result{};
    const auto started = std::chrono::steady_clock::now();
    const auto caps = sandbox_.capabilities();
    result.isolation_level = caps.level;
    result.sandbox_backend = caps.backend;

    // Assemble effective policy: request override > runner default > allowlist.
    SandboxPolicy eff_policy = request.policy_override.value_or(default_policy_);
    if (request.read_only_phase && eff_policy.mode != ExecutionMode::ReadOnly) {
        eff_policy.mode = ExecutionMode::ReadOnly;
    }
    if (!allowlist.empty()) {
        eff_policy.allow_patterns = allowlist;
    }

    const PolicyEvaluation eval = sandbox_.evaluate_policy(request.command, eff_policy);
    result.policy_decision = eval.decision;

    if (eval.decision == PolicyDecision::Deny) {
        result.allowed = false;
        result.exit_code = -1;
        result.rejection_reason = eval.reason;
        return result;
    }

    if (eval.decision == PolicyDecision::Ask) {
        // Fail-closed in headless / unattended mode.
        if (!eff_policy.interactive || !eff_policy.ask_approver) {
            result.allowed = false;
            result.policy_decision = PolicyDecision::Deny;
            result.exit_code = -1;
            result.rejection_reason = "Ask decision auto-denied (fail-closed unattended): " + eval.reason;
            return result;
        }
        if (!eff_policy.ask_approver(request.command, eval.reason)) {
            result.allowed = false;
            result.policy_decision = PolicyDecision::Deny;
            result.exit_code = -1;
            result.rejection_reason = "Ask decision denied by user: " + eval.reason;
            return result;
        }
        result.policy_decision = PolicyDecision::Allow;
    }

    std::vector<std::string> argv;
    std::string parse_err;
    if (!parse_safe_argv(request.command, argv, parse_err)) {
        result.allowed = false;
        result.policy_decision = PolicyDecision::Deny;
        result.exit_code = -1;
        result.rejection_reason = parse_err;
        return result;
    }

    result.allowed = true;

    const auto scrubbed_env = build_scrubbed_env(request.extra_env);

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE out_read = nullptr, out_write = nullptr;
    HANDLE err_read = nullptr, err_write = nullptr;

    if (!CreatePipe(&out_read, &out_write, &sa, 0) || !CreatePipe(&err_read, &err_write, &sa, 0)) {
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        if (err_read) CloseHandle(err_read);
        if (err_write) CloseHandle(err_write);
        result.exit_code = -1;
        result.stderr_text = "Failed to create process pipes";
        return result;
    }

    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);

    // Create Win32 Job Object with KILL_ON_JOB_CLOSE so entire process tree (children & grandchildren)
    // is terminated atomically on timeout, cancel, or exit.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    STARTUPINFOW si{};
    si.cb = sizeof(STARTUPINFOW);
    si.hStdOutput = out_write;
    si.hStdError = err_write;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.dwFlags |= STARTF_USESTDHANDLES;

    std::wstring search_path;
    for (const auto& [k, v] : scrubbed_env) {
        if (to_lower_copy(k) == "path") {
            search_path = utf8_to_wide(v);
            break;
        }
    }

    const std::wstring resolved_exe = resolve_win32_executable(argv[0], search_path);
    std::wstring app_name;
    std::wstring cmd_line;

    if (!resolved_exe.empty() &&
        (ends_with_ci(resolved_exe, L".cmd") || ends_with_ci(resolved_exe, L".bat"))) {
        // Batch/CMD shims (e.g., npm.cmd / pnpm.cmd): reject any arg containing cmd metacharacters.
        for (const auto& a : argv) {
            if (a.find_first_of("&|><;^%!\r\n") != std::string::npos) {
                if (job) CloseHandle(job);
                CloseHandle(out_read);
                CloseHandle(out_write);
                CloseHandle(err_read);
                CloseHandle(err_write);
                result.allowed = false;
                result.exit_code = -1;
                result.rejection_reason = "Refused unsafe metacharacter in batch shim argument";
                return result;
            }
        }
        std::vector<std::string> shim_argv;
        shim_argv.reserve(argv.size() + 3);
        shim_argv.push_back("cmd.exe");
        shim_argv.push_back("/d");
        shim_argv.push_back("/c");
        shim_argv.push_back(argv[0]);
        for (std::size_t i = 1; i < argv.size(); ++i) {
            shim_argv.push_back(argv[i]);
        }
        app_name = resolve_win32_executable("cmd.exe", search_path);
        cmd_line = build_win32_command_line(shim_argv);
    } else if (!resolved_exe.empty()) {
        // Direct native executable spawn — zero cmd.exe!
        app_name = resolved_exe;
        cmd_line = build_win32_command_line(argv);
    } else {
        cmd_line = build_win32_command_line(argv);
    }

    std::wstring work_dir = request.working_dir.empty()
        ? std::filesystem::current_path().wstring()
        : request.working_dir.wstring();

    std::wstring env_block = request.scrub_env ? build_win32_env_block(scrubbed_env) : std::wstring{};
    LPVOID env_ptr = request.scrub_env ? static_cast<LPVOID>(env_block.data()) : nullptr;

    PROCESS_INFORMATION pi{};
    const DWORD create_flags = CREATE_NO_WINDOW | CREATE_SUSPENDED |
                               (request.scrub_env ? CREATE_UNICODE_ENVIRONMENT : 0);

    BOOL created = FALSE;
    // Try restricted token spawn (DISABLE_MAX_PRIVILEGE) when not in DangerFullAccess.
    if (eff_policy.mode != ExecutionMode::DangerFullAccess) {
        HANDLE self_tok = nullptr;
        if (OpenProcessToken(GetCurrentProcess(),
                             TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_QUERY,
                             &self_tok)) {
            HANDLE restricted_tok = nullptr;
            if (CreateRestrictedToken(self_tok, DISABLE_MAX_PRIVILEGE, 0, nullptr, 0, nullptr, 0,
                                      nullptr, &restricted_tok)) {
                created = CreateProcessAsUserW(
                    restricted_tok,
                    app_name.empty() ? nullptr : app_name.c_str(),
                    cmd_line.data(),
                    nullptr,
                    nullptr,
                    TRUE,
                    create_flags,
                    env_ptr,
                    work_dir.c_str(),
                    &si,
                    &pi);
                CloseHandle(restricted_tok);
            }
            CloseHandle(self_tok);
        }
    }

    if (!created) {
        created = CreateProcessW(
            app_name.empty() ? nullptr : app_name.c_str(),
            cmd_line.data(),
            nullptr,
            nullptr,
            TRUE,
            create_flags,
            env_ptr,
            work_dir.c_str(),
            &si,
            &pi);
    }

    CloseHandle(out_write);
    CloseHandle(err_write);

    if (!created) {
        if (job) CloseHandle(job);
        CloseHandle(out_read);
        CloseHandle(err_read);
        result.exit_code = -1;
        result.stderr_text = "CreateProcessW failed for command: " + request.command;
        return result;
    }

    if (job) {
        AssignProcessToJobObject(job, pi.hProcess);
    }
    ResumeThread(pi.hThread);

    bool out_trunc = false;
    bool err_trunc = false;
    const std::size_t cap = request.max_output_bytes;

    auto drain_pipe = [](HANDLE pipe, std::string& target, std::size_t max_bytes, bool& truncated) {
        std::array<char, 4096> buf{};
        DWORD bytes_read = 0;
        while (ReadFile(pipe, buf.data(), static_cast<DWORD>(buf.size()), &bytes_read, nullptr) &&
               bytes_read > 0) {
            append_capped(target, buf.data(), static_cast<std::size_t>(bytes_read), max_bytes, truncated);
        }
    };

    std::thread out_thread(drain_pipe, out_read, std::ref(result.stdout_text), cap, std::ref(out_trunc));
    std::thread err_thread(drain_pipe, err_read, std::ref(result.stderr_text), cap, std::ref(err_trunc));

    const bool has_timeout = request.timeout.count() > 0;
    const auto deadline = started + request.timeout;

    while (true) {
        const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 40);
        if (wait_rc == WAIT_OBJECT_0) {
            DWORD code = 1;
            if (GetExitCodeProcess(pi.hProcess, &code)) {
                result.exit_code = static_cast<int>(code);
            } else {
                result.exit_code = -1;
            }
            break;
        }
        if (request.cancel_flag && request.cancel_flag->load()) {
            result.cancelled = true;
            if (job) {
                TerminateJobObject(job, 130);
            } else {
                TerminateProcess(pi.hProcess, 130);
            }
            WaitForSingleObject(pi.hProcess, 2000);
            result.exit_code = 130;
            break;
        }
        if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
            result.timed_out = true;
            if (job) {
                TerminateJobObject(job, 124);
            } else {
                TerminateProcess(pi.hProcess, 124);
            }
            WaitForSingleObject(pi.hProcess, 2000);
            result.exit_code = 124;
            break;
        }
    }

    // Closing the Job Object triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE for any remaining
    // child or grandchild processes, guaranteeing pipe handles close and zero orphans survive.
    if (job) {
        CloseHandle(job);
    }

    out_thread.join();
    err_thread.join();

    CloseHandle(out_read);
    CloseHandle(err_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    result.output_truncated = out_trunc || err_trunc;
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        result.exit_code = -1;
        result.stderr_text = "Failed to create pipes";
        return result;
    }

    // Optionally wrap argv in OS sandbox (Linux bwrap / macOS sandbox-exec).
    std::vector<std::string> exec_argv;
    const std::filesystem::path ws_dir = request.working_dir.empty()
        ? std::filesystem::current_path()
        : std::filesystem::weakly_canonical(request.working_dir);

#ifdef __APPLE__
    if (eff_policy.mode != ExecutionMode::DangerFullAccess && caps.backend == "macos-seatbelt") {
        std::ostringstream prof;
        prof << "(version 1)\n(deny default)\n(allow process*)\n(allow sysctl-read)\n"
             << "(allow mach-lookup)\n(allow file-read*)\n";
        if (eff_policy.mode == ExecutionMode::WorkspaceWrite) {
            prof << "(allow file-write* (subpath \"" << ws_dir.string()
                 << "\") (subpath \"/tmp\") (subpath \"/private/tmp\") (literal \"/dev/null\"))\n";
        }
        if (eff_policy.allow_network) {
            prof << "(allow network*)\n";
        }
        exec_argv.push_back("/usr/bin/sandbox-exec");
        exec_argv.push_back("-p");
        exec_argv.push_back(prof.str());
        for (const auto& a : argv) exec_argv.push_back(a);
    } else {
        exec_argv = argv;
    }
#elif defined(__linux__)
    if (eff_policy.mode != ExecutionMode::DangerFullAccess &&
        (caps.backend == "linux-bwrap" || caps.backend == "linux-bwrap+landlock")) {
        exec_argv = {
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--die-with-parent",
        };
        if (eff_policy.mode == ExecutionMode::WorkspaceWrite) {
            exec_argv.push_back("--bind");
            exec_argv.push_back(ws_dir.string());
            exec_argv.push_back(ws_dir.string());
        }
        if (!eff_policy.allow_network) {
            exec_argv.push_back("--unshare-net");
        }
        exec_argv.push_back("--chdir");
        exec_argv.push_back(ws_dir.string());
        exec_argv.push_back("--");
        for (const auto& a : argv) exec_argv.push_back(a);
    } else {
        exec_argv = argv;
    }
#else
    exec_argv = argv;
#endif

    // Pre-build raw char* arrays before fork() to stay async-signal-safe.
    std::vector<char*> c_argv;
    c_argv.reserve(exec_argv.size() + 1);
    for (auto& a : exec_argv) c_argv.push_back(a.data());
    c_argv.push_back(nullptr);

    std::vector<std::string> env_strings;
    std::vector<char*> c_envp;
    if (request.scrub_env) {
        env_strings.reserve(scrubbed_env.size());
        c_envp.reserve(scrubbed_env.size() + 1);
        for (const auto& [k, v] : scrubbed_env) {
            env_strings.push_back(k + "=" + v);
        }
        for (auto& s : env_strings) c_envp.push_back(s.data());
        c_envp.push_back(nullptr);
    }

    // Resolve executable path in scrubbed PATH before fork so we can call execve directly.
    std::string resolved_bin = exec_argv[0];
    if (resolved_bin.find('/') == std::string::npos) {
        std::string search_p;
        for (const auto& [k, v] : scrubbed_env) {
            if (k == "PATH") {
                search_p = v;
                break;
            }
        }
        std::istringstream iss(search_p);
        std::string dir;
        while (std::getline(iss, dir, ':')) {
            if (dir.empty()) continue;
            std::string cand = dir + "/" + resolved_bin;
            if (access(cand.c_str(), X_OK) == 0) {
                resolved_bin = std::move(cand);
                break;
            }
        }
    }

    pid_t pid = fork();
    if (pid == 0) {
        // Place child in its own process group so kill(-pid, SIGKILL) reaps entire subtree.
        (void)setpgid(0, 0);
        if (!ws_dir.empty()) {
            (void)chdir(ws_dir.c_str());
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        if (request.scrub_env) {
            execve(resolved_bin.c_str(), c_argv.data(), c_envp.data());
        } else {
            execvp(exec_argv[0].c_str(), c_argv.data());
        }
        _exit(127);
    }

    // Also setpgid in parent to close race window.
    (void)setpgid(pid, pid);

    close(out_pipe[1]);
    close(err_pipe[1]);

    fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    bool out_open = true;
    bool err_open = true;
    bool truncated = false;
    const auto deadline = started + request.timeout;
    std::array<char, 4096> buf{};

    while (out_open || err_open) {
        if (request.cancel_flag && request.cancel_flag->load()) {
            result.cancelled = true;
            kill(-pid, SIGKILL);
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        if (request.timeout.count() > 0 && now >= deadline) {
            result.timed_out = true;
            kill(-pid, SIGKILL);
            break;
        }
        auto remaining_ms = request.timeout.count() > 0
            ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()
            : 100;
        struct pollfd fds[2]{};
        fds[0].fd = out_open ? out_pipe[0] : -1;
        fds[0].events = POLLIN;
        fds[1].fd = err_open ? err_pipe[0] : -1;
        fds[1].events = POLLIN;

        int rc = poll(fds, 2, static_cast<int>(std::min<std::int64_t>(std::max<std::int64_t>(remaining_ms, 1), 50)));
        if (rc > 0) {
            if (out_open && (fds[0].revents & (POLLIN | POLLHUP))) {
                ssize_t n = read(out_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    append_capped(result.stdout_text, buf.data(), static_cast<std::size_t>(n),
                                  request.max_output_bytes, truncated);
                } else {
                    out_open = false;
                }
            }
            if (err_open && (fds[1].revents & (POLLIN | POLLHUP))) {
                ssize_t n = read(err_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    append_capped(result.stderr_text, buf.data(), static_cast<std::size_t>(n),
                                  request.max_output_bytes, truncated);
                } else {
                    err_open = false;
                }
            }
        }
    }

    // Ensure no lingering background grandchildren survive in the process group.
    kill(-pid, SIGKILL);

    close(out_pipe[0]);
    close(err_pipe[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    if (result.timed_out) {
        result.exit_code = 124;
    } else if (result.cancelled) {
        result.exit_code = 130;
    } else if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else {
        result.exit_code = -1;
    }
    result.output_truncated = truncated;
#endif

    const auto finished = std::chrono::steady_clock::now();
    result.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(finished - started).count();
    return result;
}

}  // namespace thermal
