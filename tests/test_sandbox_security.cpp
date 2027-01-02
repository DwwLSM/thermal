#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#endif

#include "thermal/prefilter.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tools.hpp"

using namespace thermal;

namespace {

void write_text(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

void set_process_env(const char* name, const char* value) {
#ifdef _WIN32
    SetEnvironmentVariableA(name, value);
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool is_pid_alive(long long pid) {
    if (pid <= 0) return false;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return false;
    DWORD exit_code = 0;
    const BOOL ok = GetExitCodeProcess(h, &exit_code);
    CloseHandle(h);
    return ok && exit_code == STILL_ACTIVE;
#else
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

}  // namespace

int main() {
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_sandbox_security";
    std::filesystem::remove_all(ws);
    std::filesystem::create_directories(ws / ".git" / "hooks");
    std::filesystem::create_directories(ws / ".thermal");
    std::filesystem::create_directories(ws / "src");

    write_text(ws / ".git" / "hooks" / "pre-commit", "#!/bin/sh\nexit 0\n");
    write_text(ws / ".thermal" / "state.json", "{}\n");
    write_text(ws / "src" / "app.py", "print('hello')\n");

    // 1. Policy precedence: Deny > Ask > Allow + fail-closed headless Ask
    {
        OsSandbox sb;
        SandboxPolicy pol{};
        pol.mode = ExecutionMode::WorkspaceWrite;
        pol.interactive = false;  // headless
        pol.allow_patterns = {"python", "git"};
        pol.ask_patterns = {"git status", "python"};
        pol.deny_patterns = {"git status"};

        // Deny beats Ask and Allow
        auto ev_deny = sb.evaluate_policy("git status", pol);
        assert(ev_deny.decision == PolicyDecision::Deny);

        // Ask beats Allow
        auto ev_ask = sb.evaluate_policy("python --version", pol);
        assert(ev_ask.decision == PolicyDecision::Ask);

        // Unattended / headless runner MUST fail-closed (auto-deny Ask)
        LocalCommandRunner runner(sb, pol);
        CommandRequest req{};
        req.command = "python --version";
        req.working_dir = ws;
        auto ask_res = runner.run(req, pol.allow_patterns);
        assert(!ask_res.allowed);
        assert(ask_res.policy_decision == PolicyDecision::Deny);
        assert(ask_res.rejection_reason.find("fail-closed") != std::string::npos);

        // Interactive mode with approving callback allows Ask
        pol.interactive = true;
        pol.ask_approver = [](const std::string&, const std::string&) { return true; };
        runner.set_policy(pol);
        auto approved_res = runner.run(req, pol.allow_patterns);
        assert(approved_res.allowed);
        assert(approved_res.exit_code == 0);

        // Read-only mode denies mutating commands even if allowlisted
        SandboxPolicy ro{};
        ro.mode = ExecutionMode::ReadOnly;
        ro.allow_patterns = {"python", "git status"};
        assert(sb.evaluate_policy("python -c \"print(1)\"", ro).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("git status", ro).decision == PolicyDecision::Allow);

        // Workspace-write denies/asks network commands by default
        SandboxPolicy ww{};
        ww.mode = ExecutionMode::WorkspaceWrite;
        ww.allow_network = false;
        ww.allow_patterns = {"curl", "git"};
        assert(sb.evaluate_policy("curl https://example.com", ww).decision == PolicyDecision::Ask);
        assert(sb.evaluate_policy("git push origin main", ww).decision == PolicyDecision::Ask);
    }

    // 2. Shell bypass hardening (Windows %VAR%, ^, redirection, chaining)
    {
        OsSandbox sb;
        SandboxPolicy pol{};
        pol.allow_patterns = {"python", "git"};
        assert(sb.evaluate_policy("python %PATH%", pol).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("python ^-c print(1)", pol).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("git status & calc", pol).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("git status | findstr x", pol).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("git status > out.txt", pol).decision == PolicyDecision::Deny);
        assert(sb.evaluate_policy("git status $(whoami)", pol).decision == PolicyDecision::Deny);
    }

    // 3. Strict Mode blocks execution when OS sandbox reports unavailable (IsolationLevel::None)
    {
        SandboxCapabilities none_caps{};
        none_caps.level = IsolationLevel::None;
        none_caps.backend = "none";
        none_caps.os = "test";
        none_caps.detail = "Simulated unsupported OS sandbox";

        OsSandbox no_sb(none_caps);
        SandboxPolicy strict_pol{};
        strict_pol.strict_mode = true;
        strict_pol.allow_patterns = {"python"};

        auto ev = no_sb.evaluate_policy("python --version", strict_pol);
        assert(ev.decision == PolicyDecision::Deny);
        assert(ev.reason.find("Strict Mode") != std::string::npos);

        LocalCommandRunner runner(no_sb, strict_pol);
        CommandRequest req{};
        req.command = "python --version";
        req.working_dir = ws;
        auto res = runner.run(req, {"python"});
        assert(!res.allowed);
        assert(res.isolation_level == IsolationLevel::None);
        assert(res.rejection_reason.find("Strict Mode") != std::string::npos);
    }

    // 4. Anti-self-escalation path guards (.git/hooks, .thermal/) in workspace-write & prefilter
    {
        OsSandbox sb;
        LocalCommandRunner runner(sb);
        CommandPolicyConfig cp{};
        cp.execution_mode = ExecutionMode::WorkspaceWrite;
        AtomicToolRuntime rt(ws, cp, runner);

        auto idle = StateMachine::create_run("sec-paths");
        auto planning = StateMachine::begin_planning(std::move(idle));
        auto [dr, pf] = rt.draft_plan(std::move(planning), {{"content", "# p\n"}});
        assert(dr.ok);
        auto audit = StateMachine::pass_prefilter(std::move(pf));
        auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(audit));

        // Even if someone attempts to put .git/hooks or .thermal in allowlist, set_approved_allowlist strips them
        rt.set_approved_allowlist({".git/hooks/pre-commit", ".thermal/state.json", "src/app.py"});
        assert(rt.approved_allowlist().count(".git/hooks/pre-commit") == 0);
        assert(rt.approved_allowlist().count(".thermal/state.json") == 0);
        assert(rt.approved_allowlist().count("src/app.py") == 1);

        assert(rt.read_file({{"path", ".git/hooks/pre-commit"}}).ok);
        assert(rt.read_file({{"path", ".thermal/state.json"}}).ok);
        assert(rt.read_file({{"path", "src/app.py"}}).ok);

        auto hook_edit = rt.edit_file(exec_l1, {
            {"path", ".git/hooks/pre-commit"},
            {"content", "#!/bin/sh\necho pwned\n"},
        });
        assert(!hook_edit.ok);
        assert(hook_edit.error.find("Anti-self-escalation") != std::string::npos);

        auto thermal_edit = rt.edit_file(exec_l1, {
            {"path", ".thermal/state.json"},
            {"content", "{\"admin\":true}\n"},
        });
        assert(!thermal_edit.ok);
        assert(thermal_edit.error.find("Anti-self-escalation") != std::string::npos);

        // PreFilter must also reject plans trying to allowlist .git/hooks or .thermal/
        PlanPreFilter prefilter(ws);
        const std::string malicious_plan =
            "## allowlist\n- .git/hooks/pre-commit\n- .thermal/state.json\n\n"
            "## cited_files_and_symbols\n- src/app.py: print\n\n"
            "## milestones_or_steps\n- Tamper hooks\n\n"
            "## acceptance_command\npython --version\n";
        auto pf_res = prefilter.evaluate(malicious_plan);
        assert(!pf_res.passed);

        // Read-only execution mode must block even normal allowlisted writes
        CommandPolicyConfig ro_cp{};
        ro_cp.execution_mode = ExecutionMode::ReadOnly;
        AtomicToolRuntime ro_rt(ws, ro_cp, runner);
        ro_rt.set_approved_allowlist({"src/app.py"});
        assert(ro_rt.read_file({{"path", "src/app.py"}}).ok);
        auto ro_edit = ro_rt.edit_file(exec_l1, {
            {"path", "src/app.py"},
            {"content", "print('blocked')\n"},
        });
        assert(!ro_edit.ok);
        assert(ro_edit.error.find("read-only") != std::string::npos);
    }

    // 5. Host environment scrubbing: drops unrelated host vars, injects ONLY authorized secrets
    {
        set_process_env("THERMAL_HOST_LEAK_TEST", "SUPER_SECRET_HOST_VALUE_999");
        OsSandbox sb;
        LocalCommandRunner runner(sb);
        CommandRequest req{};
        req.command =
            "python -c \"import os; print('HOST=' + os.environ.get('THERMAL_HOST_LEAK_TEST','MISSING')); "
            "print('AUTH=' + os.environ.get('AUTHORIZED_KEY','MISSING'))\"";
        req.working_dir = ws;
        req.scrub_env = true;
        req.extra_env = {{"AUTHORIZED_KEY", "injected_token_val_123"}};
        auto res = runner.run(req, {"python"});
        set_process_env("THERMAL_HOST_LEAK_TEST", nullptr);

        assert(res.allowed);
        assert(res.exit_code == 0);
        assert(res.stdout_text.find("HOST=MISSING") != std::string::npos);
        assert(res.stdout_text.find("SUPER_SECRET_HOST_VALUE_999") == std::string::npos);
        assert(res.stdout_text.find("AUTH=injected_token_val_123") != std::string::npos);
    }

    // 6. Process-tree teardown on timeout & cancel (Win32 Job Object / POSIX PGID) -> ZERO orphan grandchildren!
    {
        const auto pid_file = ws / "grandchild.pid";
        const auto spawner_py = ws / "spawn_tree.py";
        write_text(
            spawner_py,
            "import subprocess, sys, time, pathlib\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "pathlib.Path(sys.argv[1]).write_text(str(p.pid), encoding='utf-8')\n"
            "time.sleep(60)\n");

        OsSandbox sb;
        LocalCommandRunner runner(sb);

        // 6a. Timeout kills parent + grandchild
        CommandRequest req{};
        req.command = "python spawn_tree.py grandchild.pid";
        req.working_dir = ws;
        req.timeout = std::chrono::milliseconds(800);
        auto res = runner.run(req, {"python"});
        assert(res.allowed);
        assert(res.timed_out);
        assert(res.exit_code == 124);

        const std::string pid_str = read_text(pid_file);
        assert(!pid_str.empty());
        const long long gpid = std::stoll(pid_str);
        // Brief grace for OS process table cleanup
        for (int i = 0; i < 15 && is_pid_alive(gpid); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        assert(!is_pid_alive(gpid));

        // 6b. Cancellation kills parent + grandchild cleanly too
        std::filesystem::remove(pid_file);
        std::atomic<bool> cancel{false};
        std::thread killer([&]() {
            for (int i = 0; i < 40; ++i) {
                if (std::filesystem::exists(pid_file) && !read_text(pid_file).empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    cancel.store(true);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            cancel.store(true);
        });

        CommandRequest creq{};
        creq.command = "python spawn_tree.py grandchild.pid";
        creq.working_dir = ws;
        creq.timeout = std::chrono::milliseconds(10000);
        creq.cancel_flag = &cancel;
        auto cres = runner.run(creq, {"python"});
        killer.join();

        assert(cres.allowed);
        assert(cres.cancelled);
        assert(cres.exit_code == 130);
        const std::string cpid_str = read_text(pid_file);
        assert(!cpid_str.empty());
        const long long cgpid = std::stoll(cpid_str);
        for (int i = 0; i < 15 && is_pid_alive(cgpid); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        assert(!is_pid_alive(cgpid));
    }

    // 7. Honest capability reporting check
    {
        const auto caps = probe_os_sandbox_capabilities();
        assert(!caps.os.empty());
        assert(!caps.backend.empty());
        assert(caps.env_scrubbing);
        assert(caps.process_tree_kill);
    }

    std::filesystem::remove_all(ws);
    std::cout << "test_sandbox_security PASSED\n";
    return 0;
}
