#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "thermal/sandbox.hpp"
#include "thermal/tools.hpp"

using namespace thermal;

namespace {

void write_text(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
}

}  // namespace

int main() {
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_tool_gates";
    std::filesystem::remove_all(ws);
    std::filesystem::create_directories(ws);

    write_text(ws / "proposal.md", "# Proposal\nFix add().\n");
    write_text(ws / "src" / "math.cpp", "int add(int a, int b) { return a - b; }\n");
    write_text(ws / "src" / "secret.cpp", "int secret() { return 42; }\n");

    AllowlistSandbox sandbox;
    LocalCommandRunner runner(sandbox);
    CommandPolicyConfig policy{};
    policy.planning_read_only_allowlist = {"git --version"};
    policy.executing_allowlist = {"git --version", "python"};
    policy.default_timeout_ms = 5000;

    AtomicToolRuntime rt(ws, policy, runner);

    // Move through Planning -> draft_plan -> PreFilterCheck -> IntentAudit -> Executing<L1>
    auto idle = StateMachine::create_run("run-gates");
    auto planning = StateMachine::begin_planning(std::move(idle));

    // Read-only command in planning works if allowlisted, blocked if not
    auto plan_cmd_ok = rt.run_cmd_planning(planning, {{"command", "git --version"}});
    assert(plan_cmd_ok.ok);
    assert(plan_cmd_ok.data["exit_code"] == 0);

    auto plan_cmd_blocked = rt.run_cmd_planning(planning, {{"command", "python -c \"print(1)\""}});
    assert(!plan_cmd_blocked.ok);

    // search_repo works inside workspace and respects workspace bounds
    auto search_ok = rt.search_repo({{"query", "int add("}});
    assert(search_ok.ok);
    assert(search_ok.data["count"] == 1);

    auto search_scoped = rt.search_repo({{"query", "add("}, {"path", "src"}});
    assert(search_scoped.ok);
    assert(search_scoped.data["count"] == 1);

    auto search_escape = rt.search_repo({{"query", "x"}, {"path", "../"}});
    assert(!search_escape.ok);

    // draft_plan consumes Planning token and writes plan.md
    auto [draft_res, prefilter] = rt.draft_plan(std::move(planning), {{"content", "# Draft Plan\n"}});
    assert(draft_res.ok);
    assert(std::filesystem::exists(ws / "plan.md"));

    auto audit = StateMachine::pass_prefilter(std::move(prefilter));
    auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(audit));

    // Set approved allowlist to src/math.cpp and src/new_file.cpp ONLY
    rt.set_approved_allowlist({"src/math.cpp", "src/new_file.cpp"});

    // GATE 1: Unread edit MUST be physically blocked
    auto unread_edit = rt.edit_file(exec_l1, {
        {"path", "src/math.cpp"},
        {"old_text", "a - b"},
        {"new_text", "a + b"},
    });
    assert(!unread_edit.ok);
    assert(unread_edit.error.find("Read-before-edit") != std::string::npos);

    // Read src/math.cpp & src/secret.cpp
    auto read_math = rt.read_file({{"path", "src/math.cpp"}});
    assert(read_math.ok);
    assert(read_math.data["exists"] == true);
    auto read_secret = rt.read_file({{"path", "src/secret.cpp"}});
    assert(read_secret.ok);

    // GATE 2: Out-of-allowlist edit MUST be physically blocked even after read_file
    auto out_of_allow = rt.edit_file(exec_l1, {
        {"path", "src/secret.cpp"},
        {"old_text", "42"},
        {"new_text", "99"},
    });
    assert(!out_of_allow.ok);
    assert(out_of_allow.error.find("allowlist") != std::string::npos);

    // GATE 3: Workspace escape MUST be physically blocked
    auto escape_edit = rt.edit_file(exec_l1, {
        {"path", "../outside.txt"},
        {"content", "nope"},
    });
    assert(!escape_edit.ok);

    // GATE 4: proposal.md edit MUST be physically blocked
    auto proposal_edit = rt.edit_file(exec_l1, {
        {"path", "proposal.md"},
        {"content", "tampered"},
    });
    assert(!proposal_edit.ok);

    // GATE 5: L1 edit to plan.md during Executing MUST be physically blocked
    auto plan_edit_l1 = rt.edit_file(exec_l1, {
        {"path", "plan.md"},
        {"content", "hacked plan"},
    });
    assert(!plan_edit_l1.ok);

    // GATE 6: Stale observation hash mismatch MUST be physically blocked
    write_text(ws / "src" / "math.cpp", "int add(int a, int b) { return a * b; }\n");
    auto stale_edit = rt.edit_file(exec_l1, {
        {"path", "src/math.cpp"},
        {"old_text", "a - b"},
        {"new_text", "a + b"},
    });
    assert(!stale_edit.ok);
    assert(stale_edit.error.find("hash mismatch") != std::string::npos);

    // Re-read src/math.cpp, then authorized edit MUST succeed
    auto reread_math = rt.read_file({{"path", "src/math.cpp"}});
    assert(reread_math.ok);
    auto valid_edit = rt.edit_file(exec_l1, {
        {"path", "src/math.cpp"},
        {"old_text", "a * b"},
        {"new_text", "a + b"},
    });
    assert(valid_edit.ok);

    // Confirmed-absent creation within allowlist MUST succeed after read_file
    auto read_new = rt.read_file({{"path", "src/new_file.cpp"}});
    assert(read_new.ok);
    assert(read_new.data["exists"] == false);
    auto create_new = rt.edit_file(exec_l1, {
        {"path", "src/new_file.cpp"},
        {"content", "int newly_created() { return 1; }\n"},
    });
    assert(create_new.ok);
    assert(create_new.data["created"] == true);

    // GATE 7: Disallowed command & shell injection MUST be physically blocked
    auto bad_cmd = rt.run_cmd_executing(exec_l1, {{"command", "del /q proposal.md"}});
    assert(!bad_cmd.ok);
    auto inject_cmd = rt.run_cmd_executing(exec_l1, {{"command", "git --version && echo pwned"}});
    assert(!inject_cmd.ok);

    // GATE 8: Escalate from L1 -> Escalated -> elevate to L2 -> update_plan resets to PreFilterCheck
    auto [esc_res, escalated] = rt.escalate(std::move(exec_l1), {
        {"observed_facts", nlohmann::json::array({"src/math.cpp had wrong operator"})},
        {"conflict_point", "premise mismatch"},
        {"blocker", "requires allowlist update"},
    });
    assert(esc_res.ok);

    auto exec_l2 = StateMachine::elevate_to_l2(std::move(escalated));
    auto [upd_res, prefilter2] = rt.update_plan(std::move(exec_l2), {
        {"content", "# Updated Plan\n"},
        {"citations", nlohmann::json::array({"src/math.cpp:add"})},
    });
    assert(upd_res.ok);
    assert(prefilter2.kind() == PhaseKind::PreFilterCheck);

    std::filesystem::remove_all(ws);
    std::cout << "test_tool_gates PASSED\n";
    return 0;
}
