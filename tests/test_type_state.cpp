#include <cassert>
#include <concepts>
#include <iostream>
#include <string>
#include <type_traits>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/phase.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tier.hpp"
#include "thermal/tool_contract.hpp"

using namespace thermal;

// ============================================================================
// 1. Compile-time Tier & Concept Verification
// ============================================================================
static_assert(ExecutionTier<TierL1>);
static_assert(ExecutionTier<TierL2>);
static_assert(!ExecutionTier<int>);

static_assert(!ElevatedTier<TierL1>, "TierL1 MUST NOT satisfy ElevatedTier");
static_assert(ElevatedTier<TierL2>, "TierL2 MUST satisfy ElevatedTier");

static_assert(!CanExpandAllowlist<TierL1>, "TierL1 MUST NOT expand path allowlist");
static_assert(CanExpandAllowlist<TierL2>, "TierL2 MUST be able to expand path allowlist");

static_assert(CanEscalateTier<TierL1>, "TierL1 MUST be able to escalate");
static_assert(!CanEscalateTier<TierL2>, "TierL2 does not escalate via L1 escalate tool");

// ============================================================================
// 2. Compile-time Dispatch Table Physical Omission Verification
// ============================================================================
template <typename Table>
concept HasUpdatePlanMember = requires(Table t) { t.update_plan; };

template <typename Table>
concept HasExpandAllowlistMember = requires(Table t) { t.expand_allowlist; };

template <typename Table>
concept HasEscalateMember = requires(Table t) { t.escalate; };

static_assert(!HasUpdatePlanMember<ToolDispatchTable<TierL1>>,
              "L1 dispatch table must physically omit update_plan");
static_assert(!HasExpandAllowlistMember<ToolDispatchTable<TierL1>>,
              "L1 dispatch table must physically omit expand_allowlist");
static_assert(HasEscalateMember<ToolDispatchTable<TierL1>>,
              "L1 dispatch table must expose escalate");

static_assert(HasUpdatePlanMember<ToolDispatchTable<TierL2>>,
              "L2 dispatch table must expose update_plan");
static_assert(HasExpandAllowlistMember<ToolDispatchTable<TierL2>>,
              "L2 dispatch table must expose expand_allowlist");
static_assert(!HasEscalateMember<ToolDispatchTable<TierL2>>,
              "L2 dispatch table must omit L1 escalate");

// ============================================================================
// 3. Compile-time Phase Type-State Verification
// ============================================================================
struct DummyHandler {
    ToolResult operator()(const nlohmann::json&) const {
        return ToolResult::success(nlohmann::json::object());
    }
};

template <typename Token>
concept CanInvokeDraftPlan = requires(Token&& tok, const nlohmann::json& args, DummyHandler h) {
    invoke_draft_plan(std::move(tok), args, h);
};

template <typename Token>
concept CanInvokeEditFile = requires(const Token& tok, const nlohmann::json& args, DummyHandler h) {
    invoke_edit_file(tok, args, h);
};

template <typename Token>
concept CanInvokeUpdatePlan = requires(Token&& tok, const nlohmann::json& args, DummyHandler h) {
    invoke_update_plan(std::move(tok), args, h);
};

template <typename Token>
concept CanInvokeEscalate = requires(Token&& tok, const nlohmann::json& args, DummyHandler h) {
    invoke_escalate(std::move(tok), args, h);
};

// draft_plan is Planning-only
static_assert(CanInvokeDraftPlan<PhaseToken<phase::Planning>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::Idle>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::PreFilterCheck>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::IntentAudit>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::Executing<TierL1>>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::Executing<TierL2>>>);
static_assert(!CanInvokeDraftPlan<PhaseToken<phase::Verifying>>);

// edit_file is Executing<Tier>-only (pre-verification writes are unrepresentable)
static_assert(CanInvokeEditFile<PhaseToken<phase::Executing<TierL1>>>);
static_assert(CanInvokeEditFile<PhaseToken<phase::Executing<TierL2>>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::Idle>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::Planning>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::PreFilterCheck>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::IntentAudit>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::Verifying>>);
static_assert(!CanInvokeEditFile<PhaseToken<phase::Escalated>>);

// update_plan is Executing<TierL2>-only (L1 CANNOT call update_plan)
static_assert(CanInvokeUpdatePlan<PhaseToken<phase::Executing<TierL2>>>);
static_assert(!CanInvokeUpdatePlan<PhaseToken<phase::Executing<TierL1>>>);
static_assert(!CanInvokeUpdatePlan<PhaseToken<phase::Planning>>);
static_assert(!CanInvokeUpdatePlan<PhaseToken<phase::PreFilterCheck>>);
static_assert(!CanInvokeUpdatePlan<PhaseToken<phase::IntentAudit>>);

// escalate is Executing<TierL1>-only
static_assert(CanInvokeEscalate<PhaseToken<phase::Executing<TierL1>>>);
static_assert(!CanInvokeEscalate<PhaseToken<phase::Executing<TierL2>>>);
static_assert(!CanInvokeEscalate<PhaseToken<phase::Planning>>);

// PhaseTokens are move-only (non-copyable, non-default-constructible)
static_assert(!std::is_copy_constructible_v<PhaseToken<phase::Planning>>);
static_assert(!std::is_copy_assignable_v<PhaseToken<phase::Planning>>);
static_assert(!std::is_default_constructible_v<PhaseToken<phase::Planning>>);
static_assert(std::is_move_constructible_v<PhaseToken<phase::Planning>>);

int main() {
    // Verify default RunConfig planner tier is L2
    RunConfig defaults{};
    assert(defaults.planner_tier == TierKind::L2);
    assert(defaults.budgets.max_plan_rejections == 3);

    // Verify JSON config round-trip
    auto cfg = RunConfig::from_json(nlohmann::json{
        {"planner_tier", "L1"},
        {"budgets", {{"max_plan_rejections", 5}}},
    });
    assert(cfg.planner_tier == TierKind::L1);
    assert(cfg.budgets.max_plan_rejections == 5);

    // Runtime end-to-end linear token transitions:
    // Idle -> Planning -> draft_plan -> PreFilterCheck -> IntentAudit -> Executing<L1>
    // -> escalate -> Escalated -> elevate_to_l2 -> Executing<L2> -> update_plan
    // -> PreFilterCheck -> IntentAudit -> Executing<L2> -> edit_file -> Verifying -> Completed
    auto idle = StateMachine::create_run("run-m0-test");
    assert(idle.active());

    auto planning = StateMachine::begin_planning(std::move(idle));
    assert(!idle.active());
    assert(planning.active());
    assert(planning.kind() == PhaseKind::Planning);

    DummyHandler ok_handler{};
    auto [draft_res, prefilter] = invoke_draft_plan(std::move(planning), nlohmann::json::object(), ok_handler);
    assert(draft_res.ok);
    assert(!planning.active());
    assert(prefilter.active());
    assert(prefilter.kind() == PhaseKind::PreFilterCheck);

    auto audit = StateMachine::pass_prefilter(std::move(prefilter));
    assert(audit.kind() == PhaseKind::IntentAudit);

    auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(audit));
    assert(exec_l1.kind() == PhaseKind::ExecutingL1);

    auto edit_res_l1 = invoke_edit_file(exec_l1, nlohmann::json::object(), ok_handler);
    assert(edit_res_l1.ok);

    auto [esc_res, escalated] = invoke_escalate(std::move(exec_l1), nlohmann::json::object(), ok_handler);
    assert(esc_res.ok);
    assert(escalated.kind() == PhaseKind::Escalated);

    auto exec_l2 = StateMachine::elevate_to_l2(std::move(escalated));
    assert(exec_l2.kind() == PhaseKind::ExecutingL2);

    auto [upd_res, prefilter2] = invoke_update_plan(std::move(exec_l2), nlohmann::json::object(), ok_handler);
    assert(upd_res.ok);
    assert(prefilter2.kind() == PhaseKind::PreFilterCheck);

    auto audit2 = StateMachine::pass_prefilter(std::move(prefilter2));
    auto exec_l2_again = StateMachine::approve_intent_audit<TierL2>(std::move(audit2));
    auto edit_res_l2 = invoke_edit_file(exec_l2_again, nlohmann::json::object(), ok_handler);
    assert(edit_res_l2.ok);

    auto verifying = StateMachine::begin_verifying(std::move(exec_l2_again));
    assert(verifying.kind() == PhaseKind::Verifying);

    auto completed = StateMachine::mark_completed(std::move(verifying));
    assert(completed.kind() == PhaseKind::Completed);
    assert(completed.run_id() == "run-m0-test");

    // Verify sandbox seam rejects shell injection & unknown commands
    AllowlistSandbox sandbox;
    assert(sandbox.is_command_allowed("git status", {"git status", "cmake"}));
    assert(sandbox.is_command_allowed("cmake --build build", {"git status", "cmake"}));
    assert(!sandbox.is_command_allowed("git status && rm -rf /", {"git status", "cmake"}));
    assert(!sandbox.is_command_allowed("rm -rf /", {"git status", "cmake"}));

    // Verify OpenSSL-backed httplib::SSLClient compiles & links cleanly
    httplib::SSLClient ssl_probe("127.0.0.1", 443);
    (void)ssl_probe;

    std::cout << "test_type_state PASSED\n";
    return 0;
}
