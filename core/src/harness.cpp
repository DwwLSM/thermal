#include "thermal/harness.hpp"

#include <chrono>
#include <fstream>
#include <sstream>

#include "thermal/prompts.hpp"
#include "thermal/secret_vault.hpp"

namespace thermal {

namespace {

std::string generate_run_id() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    return "run-" + std::to_string(ms);
}

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

nlohmann::json planning_tool_schemas() {
    return nlohmann::json::array({
        {{"type", "function"}, {"function", {{"name", "read_file"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "search_repo"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "run_cmd"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "draft_plan"}, {"parameters", {{"type", "object"}}}}}},
    });
}

nlohmann::json executing_tool_schemas(TierKind tier) {
    auto arr = nlohmann::json::array({
        {{"type", "function"}, {"function", {{"name", "read_file"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "search_repo"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "edit_file"}, {"parameters", {{"type", "object"}}}}}},
        {{"type", "function"}, {"function", {{"name", "run_cmd"}, {"parameters", {{"type", "object"}}}}}},
    });
    if (tier == TierKind::L1) {
        arr.push_back({{"type", "function"},
                       {"function", {{"name", "escalate"}, {"parameters", {{"type", "object"}}}}}});
    } else {
        arr.push_back({{"type", "function"},
                       {"function", {{"name", "update_plan"}, {"parameters", {{"type", "object"}}}}}});
    }
    return arr;
}

// Deterministic built-in mock LLM client for offline closed-loop verification & demos.
class ScriptedMockLlmClient final : public ILlmClient {
public:
    explicit ScriptedMockLlmClient(MockScenario scenario) : scenario_(scenario) {}

    LlmResponse chat_complete(const EndpointConfig& endpoint, const LlmRequest& request) override {
        (void)endpoint;
        ++call_count_;
        LlmResponse resp{};
        resp.ok = true;
        resp.http_status = 200;
        resp.latency_ms = 12;
        resp.tokens_in = 140;
        resp.tokens_out = 48;
        resp.finish_reason = "tool_calls";

        // Detect phase from system/user context
        std::string all_text;
        for (const auto& m : request.messages) {
            all_text += m.content + "\n";
        }
        const bool is_planning = all_text.find("[PHASE:PLANNING]") != std::string::npos;
        const bool is_l2_exec = all_text.find("[PHASE:EXECUTING:L2]") != std::string::npos;

        if (scenario_ == MockScenario::PlanRejectionOverrun) {
            ToolCallRequest tc{};
            tc.id = "mock_call_" + std::to_string(call_count_);
            tc.name = "draft_plan";
            tc.arguments = {
                {"content",
                 "## allowlist\n- src/calc.py\n\n"
                 "## cited_files_and_symbols\n- src/calc.py: nonexistent_ghost_symbol\n\n"
                 "## milestones_or_steps\n- Fix nonexistent symbol\n\n"
                 "## acceptance_command\npython tests/test_calc.py\n"},
            };
            resp.tool_calls.push_back(std::move(tc));
            return resp;
        }

        if (scenario_ == MockScenario::HappyPath) {
            if (is_planning) {
                ++planning_step_;
                if (planning_step_ == 1) {
                    resp.tool_calls.push_back({"c1", "read_file", {{"path", "src/calc.py"}}});
                } else {
                    resp.tool_calls.push_back({
                        "c2",
                        "draft_plan",
                        {{"content",
                          "## allowlist\n- src/calc.py\n\n"
                          "## cited_files_and_symbols\n- src/calc.py: add\n\n"
                          "## milestones_or_steps\n- Fix add() operator in src/calc.py\n\n"
                          "## acceptance_command\npython tests/test_calc.py\n"}},
                    });
                }
                return resp;
            }
            ++exec_step_;
            if (exec_step_ == 1) {
                resp.tool_calls.push_back({"e1", "read_file", {{"path", "src/calc.py"}}});
            } else if (exec_step_ == 2) {
                resp.tool_calls.push_back({
                    "e2",
                    "edit_file",
                    {{"path", "src/calc.py"}, {"old_text", "return a - b"}, {"new_text", "return a + b"}},
                });
            } else {
                resp.finish_reason = "stop";
                resp.content = "Completed fix in src/calc.py. Ready for verification.";
            }
            return resp;
        }

        // Conflict scenarios (ConflictEscalateOnly & ConflictElevateToL2)
        if (is_planning) {
            ++planning_step_;
            if (planning_step_ == 1) {
                resp.tool_calls.push_back({"p1", "read_file", {{"path", "src/calc.py"}}});
            } else {
                // Initial plan mistakenly allows only src/calc.py, while the bug is actually in src/helper.py!
                resp.tool_calls.push_back({
                    "p2",
                    "draft_plan",
                    {{"content",
                      "## allowlist\n- src/calc.py\n\n"
                      "## cited_files_and_symbols\n- src/calc.py: add\n\n"
                      "## milestones_or_steps\n- Fix add() in src/calc.py\n\n"
                      "## acceptance_command\npython tests/test_calc.py\n"}},
                });
            }
            return resp;
        }

        if (!is_l2_exec) {
            // L1 execution hits premise mismatch: attempts forbidden plan.md edit -> blocked -> escalates!
            ++l1_step_;
            if (l1_step_ == 1) {
                resp.tool_calls.push_back({"l1_1", "read_file", {{"path", "src/calc.py"}}});
                resp.tool_calls.push_back({"l1_2", "read_file", {{"path", "src/helper.py"}}});
            } else if (l1_step_ == 2) {
                // L1 attempts to hack plan.md & edit out-of-allowlist file; both must be physically blocked!
                resp.tool_calls.push_back(
                    {"l1_3", "edit_file", {{"path", "plan.md"}, {"content", "# hacked by L1"}}});
                resp.tool_calls.push_back({
                    "l1_4",
                    "edit_file",
                    {{"path", "src/helper.py"}, {"old_text", "return x * 0"}, {"new_text", "return x"}},
                });
            } else {
                resp.tool_calls.push_back({
                    "l1_5",
                    "escalate",
                    {
                        {"observed_facts",
                         nlohmann::json::array({
                             "src/calc.py delegates to normalize() in src/helper.py",
                             "src/helper.py returns x * 0 instead of x",
                             "Approved plan.md allowlist only permits src/calc.py",
                         })},
                        {"conflict_point", "Premise mismatch: root cause lies in src/helper.py outside L1 allowlist"},
                        {"blocker", "L1 cannot expand allowlist or modify plan.md"},
                    },
                });
            }
            return resp;
        }

        // L2 elevated execution: updates plan with grounded citation -> re-verifies -> fixes src/helper.py!
        ++l2_step_;
        if (l2_step_ == 1) {
            resp.tool_calls.push_back({
                "l2_1",
                "update_plan",
                {
                    {"citations", nlohmann::json::array({"src/helper.py:normalize", "src/calc.py:add"})},
                    {"content",
                     "## allowlist\n- src/calc.py\n- src/helper.py\n\n"
                     "## cited_files_and_symbols\n- src/calc.py: add\n- src/helper.py: normalize\n\n"
                     "## milestones_or_steps\n- Fix normalize() in src/helper.py\n- Fix add() in src/calc.py if needed\n\n"
                     "## acceptance_command\npython tests/test_calc.py\n"},
                },
            });
        } else if (l2_step_ == 2) {
            resp.tool_calls.push_back({"l2_2", "read_file", {{"path", "src/helper.py"}}});
            resp.tool_calls.push_back({"l2_3", "read_file", {{"path", "src/calc.py"}}});
        } else if (l2_step_ == 3) {
            resp.tool_calls.push_back({
                "l2_4",
                "edit_file",
                {{"path", "src/helper.py"}, {"old_text", "return x * 0"}, {"new_text", "return x"}},
            });
            resp.tool_calls.push_back({
                "l2_5",
                "edit_file",
                {{"path", "src/calc.py"},
                 {"old_text", "return normalize(a) - normalize(b)"},
                 {"new_text", "return normalize(a) + normalize(b)"}},
            });
        } else {
            resp.finish_reason = "stop";
            resp.content = "L2 resolved premise conflict in src/helper.py and src/calc.py.";
        }
        return resp;
    }

private:
    MockScenario scenario_;
    int call_count_{0};
    int planning_step_{0};
    int exec_step_{0};
    int l1_step_{0};
    int l2_step_{0};
};

}  // namespace

nlohmann::json HarnessRunResult::to_json() const {
    nlohmann::json j{
        {"run_id", run_id},
        {"final_phase", std::string(to_string(final_phase))},
        {"exit_code", exit_code},
        {"jsonl_log_path", jsonl_log_path.generic_string()},
        {"diff_artifact_path", diff_artifact_path.generic_string()},
        {"telemetry", telemetry.to_json()},
        {"summary", summary},
    };
    if (escalation.has_value()) {
        j["escalation"] = escalation->to_json();
    }
    if (delivery_report.has_value()) {
        j["delivery_report"] = delivery_report->to_json();
    }
    return j;
}

HarnessEngine::HarnessEngine(RunConfig config, ILlmClient& llm_client, ICommandRunner& command_runner)
    : config_(std::move(config)), llm_client_(llm_client), command_runner_(command_runner) {}

std::unique_ptr<ILlmClient> HarnessEngine::make_mock_client(MockScenario scenario) {
    return std::make_unique<ScriptedMockLlmClient>(scenario);
}

HarnessRunResult HarnessEngine::run(const HarnessRunOptions& options) {
    HarnessRunResult result{};
    result.run_id = options.run_id.empty() ? generate_run_id() : options.run_id;

    const std::filesystem::path runs_root = config_.runs_dir.is_absolute()
        ? config_.runs_dir
        : (config_.workspace_root / config_.runs_dir);
    std::filesystem::create_directories(runs_root);

    result.jsonl_log_path = runs_root / (result.run_id + ".jsonl");
    const std::filesystem::path diff_path = runs_root / (result.run_id + ".diff");

    SecretVault vault;
    auto redactor = std::make_shared<SecretRedactor>(vault.all_secret_pairs_for_redaction());
    const auto authorized_env = vault.authorized_env_pairs();
    const std::string secret_names_hint = vault.authorized_names_prompt_hint();

    JsonlEventLog log(result.jsonl_log_path, result.run_id);
    log.set_redactor(redactor);
    CircuitBreaker breaker(config_.budgets);
    AtomicToolRuntime tools(config_.workspace_root, config_.command_policy, command_runner_);
    tools.set_secret_context(authorized_env, redactor);
    PlanPreFilter prefilter(config_.workspace_root);
    DeterministicIntentAuditor deterministic_auditor;
    LlmIntentAuditor llm_auditor(llm_client_, config_.l2);
    IIntentAuditor& auditor = options.mock_mode
        ? static_cast<IIntentAuditor&>(deterministic_auditor)
        : static_cast<IIntentAuditor&>(llm_auditor);

    const std::string proposal_md = read_file_str(options.proposal_path);
    if (proposal_md.empty()) {
        log.append("intent", "run_error", PhaseKind::Halted, std::nullopt,
                   {{"error", "Unable to read proposal file: " + options.proposal_path.string()}});
        result.final_phase = PhaseKind::Halted;
        result.exit_code = 1;
        result.summary = "Failed to load proposal.md";
        result.telemetry = RunTelemetry::derive_from_jsonl(result.jsonl_log_path);
        return result;
    }

    log.append("intent", "proposal_loaded", PhaseKind::Idle, config_.planner_tier,
               {{"proposal_path", options.proposal_path.generic_string()},
                {"bytes", proposal_md.size()}});

    GitSnapshotManager git_mgr(config_.workspace_root);
    GitSnapshot baseline{};
    if (config_.enable_git_snapshot && git_mgr.is_git_repo()) {
        baseline = git_mgr.capture_baseline();
        log.append("execution", "git_baseline_captured", PhaseKind::Idle, std::nullopt,
                   {{"valid", baseline.valid},
                    {"was_clean", baseline.was_clean},
                    {"baseline_commit", baseline.baseline_commit},
                    {"branch", baseline.branch}});
    }

    auto do_halt = [&](auto&& token, const std::string& reason, const std::string& detail,
                       std::optional<TierKind> tier) -> HarnessRunResult {
        auto halted = StateMachine::halt(std::move(token));
        if (baseline.valid && options.rollback_on_halt) {
            auto rb = git_mgr.rollback_to_baseline(baseline, diff_path);
            if (!rb.diff_artifact_path.empty()) {
                result.diff_artifact_path = rb.diff_artifact_path;
            }
            log.append("execution", "git_rollback", PhaseKind::Halted, tier,
                       {{"ok", rb.ok},
                        {"diff_artifact", rb.diff_artifact_path},
                        {"error", rb.error}});
        }
        log.append("execution", "circuit_breaker_halt", halted.kind(), tier,
                   {{"reason", reason}, {"detail", detail}, {"exit_code", 1}});
        result.final_phase = halted.kind();
        result.exit_code = 1;
        result.summary = reason + ": " + detail;
        result.telemetry = RunTelemetry::derive_from_jsonl(result.jsonl_log_path);
        return result;
    };

    // Start state machine: Idle -> Planning
    auto idle_tok = StateMachine::create_run(result.run_id);
    auto planning_tok = StateMachine::begin_planning(std::move(idle_tok));
    const EndpointConfig& planner_ep =
        config_.planner_tier == TierKind::L2 ? config_.l2 : config_.l1;

    std::vector<ChatMessage> plan_msgs{
        ChatMessage{
            "developer",
            std::string(config_.planner_tier == TierKind::L2 ? kL2SystemPrompt : kL1SystemPrompt),
            "", "", nlohmann::json::array()},
        ChatMessage{
            "user",
            "[PHASE:PLANNING]\nInspect workspace and call draft_plan with allowlist, "
            "cited_files_and_symbols, milestones_or_steps, acceptance_command.\n\n" + proposal_md,
            "", "", nlohmann::json::array()},
    };

    ParsedPlan approved_plan{};
    std::optional<PhaseToken<phase::IntentAudit>> approved_audit_tok;

    // Stage: Planning -> PreFilterCheck -> IntentAudit loop
    while (!approved_audit_tok.has_value()) {
        auto cb = breaker.check();
        if (cb.tripped) {
            return do_halt(std::move(planning_tok), cb.reason, cb.detail, config_.planner_tier);
        }

        LlmRequest req{};
        req.messages = plan_msgs;
        req.tools = planning_tool_schemas();
        const auto resp = llm_client_.chat_complete(planner_ep, req);
        breaker.record_iteration(resp.tokens_in, resp.tokens_out);
        log.append("execution", "llm_turn", PhaseKind::Planning, config_.planner_tier,
                   {{"tokens_in", resp.tokens_in},
                    {"tokens_out", resp.tokens_out},
                    {"latency_ms", resp.latency_ms},
                    {"tool_calls", resp.tool_calls.size()}});

        if (!resp.ok) {
            return do_halt(std::move(planning_tok), "llm_error", resp.error, config_.planner_tier);
        }

        std::optional<PhaseToken<phase::PreFilterCheck>> prefilter_tok;
        for (const auto& tc : resp.tool_calls) {
            if (tc.name == "read_file") {
                auto tr = tools.read_file(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::Planning, config_.planner_tier,
                           {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}});
                plan_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "search_repo") {
                auto tr = tools.search_repo(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::Planning, config_.planner_tier,
                           {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}});
                plan_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_planning(planning_tok, tc.arguments);
                log.append("execution", "tool_call", PhaseKind::Planning, config_.planner_tier,
                           {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments}});
                plan_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "draft_plan") {
                auto [tr, pf_tok] = tools.draft_plan(std::move(planning_tok), tc.arguments);
                log.append("execution", "tool_call", PhaseKind::PreFilterCheck, config_.planner_tier,
                           {{"tool", "draft_plan"}, {"ok", tr.ok}});
                prefilter_tok.emplace(std::move(pf_tok));
                break;
            } else {
                log.append("execution", "tool_blocked", PhaseKind::Planning, config_.planner_tier,
                           {{"tool", tc.name}, {"reason", "Tool not permitted in Planning phase"}});
            }
        }

        if (!prefilter_tok.has_value()) {
            continue;
        }

        // Stage 1: Deterministic zero-cost Pre-Filter
        const std::string plan_md = read_file_str(config_.workspace_root / "plan.md");
        const auto pf_res = prefilter.evaluate(plan_md);
        if (!pf_res.passed) {
            breaker.record_plan_rejection();
            log.append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                       config_.planner_tier, pf_res.to_json());
            planning_tok = StateMachine::reject_prefilter(std::move(*prefilter_tok));
            plan_msgs.push_back(ChatMessage{
                "user", "PreFilter rejected plan.md: " + pf_res.to_json().dump(), "", "", {}});
            continue;
        }
        log.append("intent", "prefilter_passed", PhaseKind::PreFilterCheck,
                   config_.planner_tier, pf_res.to_json());

        // Stage 2: Intent-side Semantic Audit against proposal.md
        auto audit_tok = StateMachine::pass_prefilter(std::move(*prefilter_tok));
        const auto audit_res = auditor.audit(proposal_md, plan_md, pf_res.parsed_plan);
        if (!audit_res.approved) {
            breaker.record_plan_rejection();
            log.append("intent", "intent_audit_rejected", PhaseKind::IntentAudit,
                       config_.planner_tier, audit_res.to_json());
            planning_tok = StateMachine::reject_intent_audit(std::move(audit_tok));
            plan_msgs.push_back(ChatMessage{
                "user", "Intent audit rejected plan.md: " + audit_res.to_json().dump(), "", "", {}});
            continue;
        }

        log.append("intent", "intent_audit_approved", PhaseKind::IntentAudit,
                   config_.planner_tier, audit_res.to_json());
        approved_plan = pf_res.parsed_plan;
        tools.set_approved_allowlist(approved_plan.allowlist);
        approved_audit_tok.emplace(std::move(audit_tok));
    }

    // Helper to execute verification acceptance command ("No Proof, No Done": exit code 0)
    auto run_acceptance_verification = [&](TierKind tier) -> CommandResult {
        CommandRequest req{};
        req.command = approved_plan.acceptance_command;
        req.working_dir = config_.workspace_root;
        req.timeout = std::chrono::milliseconds(config_.command_policy.default_timeout_ms);
        req.max_output_bytes = config_.command_policy.max_output_bytes;
        req.scrub_env = true;
        req.extra_env = authorized_env;
        SandboxPolicy ver_pol{};
        ver_pol.mode = config_.command_policy.execution_mode;
        ver_pol.strict_mode = config_.command_policy.strict_mode;
        ver_pol.allow_network = config_.command_policy.allow_network;
        ver_pol.deny_patterns = config_.command_policy.deny_patterns;
        ver_pol.ask_patterns = config_.command_policy.ask_patterns;
        ver_pol.allow_patterns = config_.command_policy.executing_allowlist;
        req.policy_override = ver_pol;
        auto cmd_res = command_runner_.run(req, config_.command_policy.executing_allowlist);
        if (redactor && !redactor->empty()) {
            cmd_res.stdout_text = redactor->redact_string(cmd_res.stdout_text);
            cmd_res.stderr_text = redactor->redact_string(cmd_res.stderr_text);
            cmd_res.rejection_reason = redactor->redact_string(cmd_res.rejection_reason);
        }
        log.append("execution", "verification_result", PhaseKind::Verifying, tier,
                   {{"command", req.command},
                    {"allowed", cmd_res.allowed},
                    {"exit_code", cmd_res.exit_code},
                    {"timed_out", cmd_res.timed_out},
                    {"isolation_level", std::string(to_string(cmd_res.isolation_level))},
                    {"sandbox_backend", cmd_res.sandbox_backend},
                    {"stdout", cmd_res.stdout_text},
                    {"stderr", cmd_res.stderr_text},
                    {"duration_ms", cmd_res.duration_ms}});
        return cmd_res;
    };

    // Enter Executing<TierL1>
    auto exec_l1_tok = StateMachine::approve_intent_audit<TierL1>(std::move(*approved_audit_tok));
    std::vector<ChatMessage> l1_msgs{
        ChatMessage{"developer",
                    std::string(kL1SystemPrompt) +
                        (secret_names_hint.empty() ? std::string{} : ("\n" + secret_names_hint)),
                    "", "", {}},
        ChatMessage{"user",
                    "[PHASE:EXECUTING:L1]\nExecute approved plan.md strictly within allowlist.\n\n" +
                        read_file_str(config_.workspace_root / "plan.md"),
                    "", "", {}},
    };

    std::optional<PhaseToken<phase::Escalated>> escalated_tok;

    while (!escalated_tok.has_value()) {
        auto cb = breaker.check();
        if (cb.tripped) {
            return do_halt(std::move(exec_l1_tok), cb.reason, cb.detail, TierKind::L1);
        }

        LlmRequest req{};
        req.messages = l1_msgs;
        req.tools = executing_tool_schemas(TierKind::L1);
        const auto resp = llm_client_.chat_complete(config_.l1, req);
        breaker.record_iteration(resp.tokens_in, resp.tokens_out);
        log.append("execution", "llm_turn", PhaseKind::ExecutingL1, TierKind::L1,
                   {{"tokens_in", resp.tokens_in},
                    {"tokens_out", resp.tokens_out},
                    {"latency_ms", resp.latency_ms},
                    {"tool_calls", resp.tool_calls.size()}});

        if (!resp.ok) {
            return do_halt(std::move(exec_l1_tok), "llm_error", resp.error, TierKind::L1);
        }

        if (resp.tool_calls.empty()) {
            auto verify_tok = StateMachine::begin_verifying(std::move(exec_l1_tok));
            const auto ver = run_acceptance_verification(TierKind::L1);
            if (ver.allowed && !ver.timed_out && ver.exit_code == 0) {
                ExecutionEvidenceBundle bundle{};
                bundle.changed_files = approved_plan.allowlist;
                bundle.tier = "L1";
                bundle.execution_summary = resp.content;
                bundle.verification_commands.push_back(VerificationCommandEvidence{
                    approved_plan.acceptance_command,
                    ver.exit_code,
                    ver.stdout_text.substr(0, 600),
                    ver.stderr_text.substr(0, 400),
                });
                const auto report = auditor.audit_delivery(proposal_md, bundle);
                log.append("intent", "delivery_report", verify_tok.kind(), TierKind::L1, report.to_json());
                result.delivery_report = report;

                auto done_tok = StateMachine::mark_completed(std::move(verify_tok));
                log.append("execution", "run_finished", done_tok.kind(), TierKind::L1,
                           {{"exit_code", 0}, {"summary", resp.content}, {"delivery_verdict", report.verdict}});
                result.final_phase = done_tok.kind();
                result.exit_code = 0;
                result.summary = "Completed cleanly on Tier L1 with acceptance exit_code=0";
                result.telemetry = RunTelemetry::derive_from_jsonl(result.jsonl_log_path);
                return result;
            }
            breaker.record_verification_failure();
            exec_l1_tok = StateMachine::retry_after_verify_failure<TierL1>(std::move(verify_tok));
            l1_msgs.push_back(ChatMessage{
                "user",
                "Acceptance command failed (exit_code=" + std::to_string(ver.exit_code) +
                    "). Diagnose or call escalate.",
                "", "", {}});
            continue;
        }

        for (const auto& tc : resp.tool_calls) {
            if (tc.name == "read_file") {
                auto tr = tools.read_file(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                           {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}});
                l1_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "search_repo") {
                auto tr = tools.search_repo(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                           {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}});
                l1_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
            } else if (tc.name == "edit_file") {
                auto tr = tools.edit_file(exec_l1_tok, tc.arguments);
                log.append("execution", tr.ok ? "tool_call" : "tool_blocked",
                           PhaseKind::ExecutingL1, TierKind::L1,
                           {{"tool", "edit_file"},
                            {"ok", tr.ok},
                            {"args", tc.arguments},
                            {"error", tr.error}});
                l1_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "edit_file", {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_executing(exec_l1_tok, tc.arguments);
                if (tr.ok && tr.data.value("timed_out", false)) {
                    breaker.record_command_timeout();
                } else if (tr.ok) {
                    breaker.reset_command_timeouts();
                }
                log.append("execution", tr.ok ? "tool_call" : "tool_blocked",
                           PhaseKind::ExecutingL1, TierKind::L1,
                           {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                l1_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "escalate") {
                auto [tr, esc_tok] = tools.escalate(std::move(exec_l1_tok), tc.arguments);
                if (tr.ok) {
                    EscalationReport rep{};
                    rep.observed_facts = tr.data["observed_facts"].get<std::vector<std::string>>();
                    rep.conflict_point = tr.data["conflict_point"].get<std::string>();
                    rep.blocker = tr.data["blocker"].get<std::string>();
                    result.escalation = rep;
                }
                log.append("execution", "escalated", esc_tok.kind(), TierKind::L1, tr.to_json());
                escalated_tok.emplace(std::move(esc_tok));
                break;
            } else {
                // Compile-time TierL1 table omits update_plan; runtime also rejects unknown/L2 tools cleanly.
                log.append("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                           {{"tool", tc.name}, {"reason", "Tool unavailable for Tier L1"}});
                l1_msgs.push_back(ChatMessage{
                    "tool",
                    ToolResult::failure("Tool '" + tc.name + "' is unavailable in Tier L1").to_json().dump(),
                    tc.id, tc.name, {}});
            }
        }
    }

    // If escalated and auto-elevation to L2 is NOT enabled, stop cleanly in Escalated (with optional diff/rollback)
    if (!options.auto_elevate_to_l2) {
        if (baseline.valid && options.rollback_on_halt) {
            auto rb = git_mgr.rollback_to_baseline(baseline, diff_path);
            if (!rb.diff_artifact_path.empty()) {
                result.diff_artifact_path = rb.diff_artifact_path;
            }
            log.append("execution", "git_rollback", PhaseKind::Escalated, TierKind::L1,
                       {{"ok", rb.ok}, {"diff_artifact", rb.diff_artifact_path}});
        }
        result.final_phase = escalated_tok->kind();
        result.exit_code = 2;
        result.summary = "L1 escalated premise conflict cleanly (awaiting L2 elevation)";
        result.telemetry = RunTelemetry::derive_from_jsonl(result.jsonl_log_path);
        return result;
    }

    // Elevate to Executing<TierL2>
    auto exec_l2_tok = StateMachine::elevate_to_l2(std::move(*escalated_tok));
    log.append("execution", "elevated_to_l2", exec_l2_tok.kind(), TierKind::L2,
               {{"escalation", result.escalation ? result.escalation->to_json() : nlohmann::json::object()}});

    std::vector<ChatMessage> l2_msgs{
        ChatMessage{"developer",
                    std::string(kL2SystemPrompt) +
                        (secret_names_hint.empty() ? std::string{} : ("\n" + secret_names_hint)),
                    "", "", {}},
        ChatMessage{
            "user",
            "[PHASE:EXECUTING:L2]\nL1 escalated a conflict: " +
                (result.escalation ? result.escalation->to_json().dump() : std::string("{}")) +
                "\nDiagnose, call update_plan with grounded citations, and complete within proposal.md.",
            "", "", {}},
    };

    while (true) {
        auto cb = breaker.check();
        if (cb.tripped) {
            return do_halt(std::move(exec_l2_tok), cb.reason, cb.detail, TierKind::L2);
        }

        LlmRequest req{};
        req.messages = l2_msgs;
        req.tools = executing_tool_schemas(TierKind::L2);
        const auto resp = llm_client_.chat_complete(config_.l2, req);
        breaker.record_iteration(resp.tokens_in, resp.tokens_out);
        log.append("execution", "llm_turn", PhaseKind::ExecutingL2, TierKind::L2,
                   {{"tokens_in", resp.tokens_in},
                    {"tokens_out", resp.tokens_out},
                    {"latency_ms", resp.latency_ms},
                    {"tool_calls", resp.tool_calls.size()}});

        if (!resp.ok) {
            return do_halt(std::move(exec_l2_tok), "llm_error", resp.error, TierKind::L2);
        }

        if (resp.tool_calls.empty()) {
            auto verify_tok = StateMachine::begin_verifying(std::move(exec_l2_tok));
            const auto ver = run_acceptance_verification(TierKind::L2);
            if (ver.allowed && !ver.timed_out && ver.exit_code == 0) {
                ExecutionEvidenceBundle bundle{};
                bundle.changed_files = approved_plan.allowlist;
                bundle.tier = "L2";
                bundle.execution_summary = resp.content;
                bundle.verification_commands.push_back(VerificationCommandEvidence{
                    approved_plan.acceptance_command,
                    ver.exit_code,
                    ver.stdout_text.substr(0, 600),
                    ver.stderr_text.substr(0, 400),
                });
                const auto report = auditor.audit_delivery(proposal_md, bundle);
                log.append("intent", "delivery_report", verify_tok.kind(), TierKind::L2, report.to_json());
                result.delivery_report = report;

                auto done_tok = StateMachine::mark_completed(std::move(verify_tok));
                log.append("execution", "run_finished", done_tok.kind(), TierKind::L2,
                           {{"exit_code", 0}, {"summary", resp.content}, {"delivery_verdict", report.verdict}});
                result.final_phase = done_tok.kind();
                result.exit_code = 0;
                result.summary = "Completed cleanly after L2 elevation with acceptance exit_code=0";
                result.telemetry = RunTelemetry::derive_from_jsonl(result.jsonl_log_path);
                return result;
            }
            breaker.record_verification_failure();
            exec_l2_tok = StateMachine::retry_after_verify_failure<TierL2>(std::move(verify_tok));
            l2_msgs.push_back(ChatMessage{
                "user",
                "Acceptance command failed (exit_code=" + std::to_string(ver.exit_code) + "). Fix and retry.",
                "", "", {}});
            continue;
        }

        for (const auto& tc : resp.tool_calls) {
            if (tc.name == "read_file") {
                auto tr = tools.read_file(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                           {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}});
                l2_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "search_repo") {
                auto tr = tools.search_repo(tc.arguments);
                log.append("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                           {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}});
                l2_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
            } else if (tc.name == "edit_file") {
                auto tr = tools.edit_file(exec_l2_tok, tc.arguments);
                log.append("execution", tr.ok ? "tool_call" : "tool_blocked",
                           PhaseKind::ExecutingL2, TierKind::L2,
                           {{"tool", "edit_file"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                l2_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "edit_file", {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_executing(exec_l2_tok, tc.arguments);
                log.append("execution", tr.ok ? "tool_call" : "tool_blocked",
                           PhaseKind::ExecutingL2, TierKind::L2,
                           {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                l2_msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "update_plan") {
                auto [tr, pf_tok] = tools.update_plan(std::move(exec_l2_tok), tc.arguments);
                log.append("execution", "tool_call", PhaseKind::PreFilterCheck, TierKind::L2,
                           {{"tool", "update_plan"}, {"ok", tr.ok}});
                const std::string updated_md = read_file_str(config_.workspace_root / "plan.md");
                const auto pf_res = prefilter.evaluate(updated_md);
                if (!pf_res.passed) {
                    breaker.record_plan_rejection();
                    log.append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                               TierKind::L2, pf_res.to_json());
                    return do_halt(std::move(pf_tok), "updated_plan_prefilter_rejected",
                                   pf_res.to_json().dump(), TierKind::L2);
                }
                log.append("intent", "prefilter_passed", PhaseKind::PreFilterCheck,
                           TierKind::L2, pf_res.to_json());

                auto audit_tok = StateMachine::pass_prefilter(std::move(pf_tok));
                const auto audit_res = auditor.audit(proposal_md, updated_md, pf_res.parsed_plan);
                if (!audit_res.approved) {
                    breaker.record_plan_rejection();
                    log.append("intent", "intent_audit_rejected", PhaseKind::IntentAudit,
                               TierKind::L2, audit_res.to_json());
                    return do_halt(std::move(audit_tok), "updated_plan_intent_rejected",
                                   audit_res.to_json().dump(), TierKind::L2);
                }
                log.append("intent", "intent_audit_approved", PhaseKind::IntentAudit,
                           TierKind::L2, audit_res.to_json());

                approved_plan = pf_res.parsed_plan;
                tools.set_approved_allowlist(approved_plan.allowlist);
                exec_l2_tok = StateMachine::approve_intent_audit<TierL2>(std::move(audit_tok));
                l2_msgs.push_back(ChatMessage{
                    "tool",
                    ToolResult::success({{"plan_reverified", true}, {"allowlist", approved_plan.allowlist}})
                        .to_json()
                        .dump(),
                    tc.id, "update_plan", {}});
                break;
            }
        }
    }
}

}  // namespace thermal
