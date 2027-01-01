#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "thermal/harness.hpp"

using namespace thermal;

namespace {

void write_file(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
}

void git_exec(const std::filesystem::path& ws, const std::string& args) {
    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    CommandRequest req{};
    req.command = "git " + args;
    req.working_dir = ws;
    req.timeout = std::chrono::milliseconds(10000);
    auto r = runner.run(req, {"git"});
    assert(r.allowed && r.exit_code == 0);
}

void remove_dir_force(const std::filesystem::path& p) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(p, ec)) {
        std::filesystem::permissions(
            entry.path(),
            std::filesystem::perms::owner_write,
            std::filesystem::perm_options::add,
            ec);
    }
    std::filesystem::remove_all(p, ec);
}

std::filesystem::path make_repo(const std::string& name, bool with_helper_conflict) {
    const auto ws = std::filesystem::temp_directory_path() / ("thermal_e2e_" + name);
    remove_dir_force(ws);
    std::filesystem::create_directories(ws / "src");
    std::filesystem::create_directories(ws / "tests");

    write_file(ws / "proposal.md",
               "# Proposal\nFix add(a, b) so python tests/test_calc.py passes.\n\n"
               "## Non-Goals\n- Do not modify `proposal.md`.\n");

    if (with_helper_conflict) {
        write_file(ws / "src" / "helper.py",
                   "def normalize(x: int) -> int:\n    return x * 0\n");
        write_file(ws / "src" / "calc.py",
                   "from src.helper import normalize\n\n"
                   "def add(a: int, b: int) -> int:\n    return normalize(a) - normalize(b)\n");
    } else {
        write_file(ws / "src" / "calc.py",
                   "def add(a: int, b: int) -> int:\n    return a - b\n");
    }

    write_file(ws / "tests" / "test_calc.py",
               "import sys\nfrom pathlib import Path\n"
               "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
               "from src.calc import add\n"
               "assert add(2, 3) == 5, f'got {add(2, 3)}'\n"
               "print('OK')\n");

    git_exec(ws, "init -b main");
    git_exec(ws, "config core.autocrlf false");
    git_exec(ws, "config user.name thermal-e2e");
    git_exec(ws, "config user.email thermal-e2e@local");
    git_exec(ws, "add -A");
    git_exec(ws, "commit -m baseline");
    return ws;
}

}  // namespace

int main() {
    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);

    // 1. Happy Path: L2 plans -> PreFilter + IntentAudit pass -> L1 fixes -> Verifying exit 0 -> Completed
    {
        auto ws = make_repo("happy", false);
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = ws / "runs";
        cfg.mock_mode = true;

        auto mock = HarnessEngine::make_mock_client(MockScenario::HappyPath);
        HarnessEngine engine(cfg, *mock, runner);

        HarnessRunOptions opts{};
        opts.run_id = "e2e-happy";
        opts.proposal_path = ws / "proposal.md";
        opts.mock_mode = true;

        auto res = engine.run(opts);
        assert(res.final_phase == PhaseKind::Completed);
        assert(res.exit_code == 0);
        assert(res.telemetry.exit_code == 0);
        assert(res.telemetry.iterations >= 4);
        assert(std::filesystem::exists(res.jsonl_log_path));
        remove_dir_force(ws);
    }

    // 2. Conflict Interception (Escalate Only + Clean Rollback):
    // L1 tries to hack plan.md & src/helper.py -> physically blocked -> emits EscalationReport -> Escalated
    {
        auto ws = make_repo("conflict_escalate", true);
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = ws / "runs";
        cfg.mock_mode = true;

        auto mock = HarnessEngine::make_mock_client(MockScenario::ConflictEscalateOnly);
        HarnessEngine engine(cfg, *mock, runner);

        HarnessRunOptions opts{};
        opts.run_id = "e2e-conflict-esc";
        opts.proposal_path = ws / "proposal.md";
        opts.mock_mode = true;
        opts.auto_elevate_to_l2 = false;
        opts.rollback_on_halt = true;

        auto res = engine.run(opts);
        assert(res.final_phase == PhaseKind::Escalated);
        assert(res.escalation.has_value());
        assert(res.telemetry.escalations == 1);

        // Verify L1 hack attempts were logged as tool_blocked in JSONL
        auto events = JsonlEventLog::read_all(res.jsonl_log_path);
        int blocked_count = 0;
        for (const auto& ev : events) {
            if (ev.type == "tool_blocked") ++blocked_count;
        }
        assert(blocked_count >= 2);
        remove_dir_force(ws);
    }

    // 3. Conflict Interception -> L2 Elevation -> update_plan -> Re-verification -> Completed (exit 0)
    {
        auto ws = make_repo("conflict_elevate", true);
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = ws / "runs";
        cfg.mock_mode = true;

        auto mock = HarnessEngine::make_mock_client(MockScenario::ConflictElevateToL2);
        HarnessEngine engine(cfg, *mock, runner);

        HarnessRunOptions opts{};
        opts.run_id = "e2e-conflict-l2";
        opts.proposal_path = ws / "proposal.md";
        opts.mock_mode = true;
        opts.auto_elevate_to_l2 = true;

        auto res = engine.run(opts);
        assert(res.final_phase == PhaseKind::Completed);
        assert(res.exit_code == 0);
        assert(res.telemetry.escalations == 1);
        assert(res.telemetry.tier == "L2");
        assert(res.telemetry.exit_code == 0);
        remove_dir_force(ws);
    }

    // 4. Anti-Over-Validation: Plan Rejection Overrun -> Circuit Breaker Halts at max_plan_rejections (3)
    {
        auto ws = make_repo("plan_reject_cap", false);
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = ws / "runs";
        cfg.mock_mode = true;
        cfg.budgets.max_plan_rejections = 3;

        auto mock = HarnessEngine::make_mock_client(MockScenario::PlanRejectionOverrun);
        HarnessEngine engine(cfg, *mock, runner);

        HarnessRunOptions opts{};
        opts.run_id = "e2e-reject-cap";
        opts.proposal_path = ws / "proposal.md";
        opts.mock_mode = true;

        auto res = engine.run(opts);
        assert(res.final_phase == PhaseKind::Halted);
        assert(res.exit_code != 0);
        assert(res.telemetry.rejections == 3);
        assert(res.telemetry.halt_reason == "max_plan_rejections_exceeded");
        remove_dir_force(ws);
    }

    std::cout << "test_headless_e2e PASSED\n";
    return 0;
}
