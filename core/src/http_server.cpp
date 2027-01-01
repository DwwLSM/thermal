#include "thermal/http_server.hpp"

#include <chrono>
#include <fstream>
#include <sstream>
#include <thread>

#include "thermal/sandbox.hpp"

namespace thermal {

namespace {

std::string make_session_run_id() {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    return "srv-" + std::to_string(ms);
}

void write_text(const std::filesystem::path& p, const std::string& content) {
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << content;
}

void apply_local_cors(const httplib::Request& req, httplib::Response& res) {
    const std::string origin = req.get_header_value("Origin");
    if (origin.rfind("http://127.0.0.1", 0) == 0 || origin.rfind("http://localhost", 0) == 0) {
        res.set_header("Access-Control-Allow-Origin", origin);
    } else {
        res.set_header("Access-Control-Allow-Origin", "http://127.0.0.1:5173");
    }
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
}

}  // namespace

nlohmann::json BridgeSessionState::to_json() const {
    nlohmann::json j{
        {"run_id", run_id},
        {"phase", std::string(to_string(phase))},
        {"tier", std::string(to_string(tier))},
        {"proposal_md", proposal_md},
        {"plan_md", plan_md},
        {"jsonl_log_path", jsonl_log_path.generic_string()},
        {"diff_artifact_path", diff_artifact_path.generic_string()},
        {"plan_rejections", plan_rejections},
        {"conflict_demo", conflict_demo},
        {"can_rollback", git_baseline.valid},
        {"telemetry", telemetry.to_json()},
    };
    if (prefilter.has_value()) {
        j["prefilter"] = prefilter->to_json();
    }
    if (intent_audit.has_value()) {
        j["intent_audit"] = intent_audit->to_json();
    }
    if (escalation.has_value()) {
        j["escalation"] = escalation->to_json();
    }
    return j;
}

ThermalHttpServer::ThermalHttpServer(RunConfig config, std::filesystem::path static_shell_dir)
    : config_(std::move(config)), static_shell_dir_(std::move(static_shell_dir)) {
    register_routes();
}

ThermalHttpServer::~ThermalHttpServer() {
    stop();
}

void ThermalHttpServer::ensure_log_locked() {
    if (session_.run_id.empty()) {
        session_.run_id = make_session_run_id();
    }
    const std::filesystem::path runs_root = config_.runs_dir.is_absolute()
        ? config_.runs_dir
        : (config_.workspace_root / config_.runs_dir);
    std::filesystem::create_directories(runs_root);
    session_.jsonl_log_path = runs_root / (session_.run_id + ".jsonl");
    if (!active_log_ || active_log_->run_id() != session_.run_id) {
        active_log_ = std::make_unique<JsonlEventLog>(session_.jsonl_log_path, session_.run_id);
    }
}

void ThermalHttpServer::refresh_telemetry_locked() {
    if (!session_.jsonl_log_path.empty() && std::filesystem::exists(session_.jsonl_log_path)) {
        session_.telemetry = RunTelemetry::derive_from_jsonl(session_.jsonl_log_path);
    }
}

void ThermalHttpServer::seed_demo_workspace_if_needed_locked() {
    if (!config_.mock_mode) return;
    if (!std::filesystem::exists(config_.workspace_root / "src" / "calc.py")) {
        if (session_.conflict_demo) {
            write_text(config_.workspace_root / "src" / "helper.py",
                       "def normalize(x: int) -> int:\n    return x * 0\n");
            write_text(config_.workspace_root / "src" / "calc.py",
                       "from src.helper import normalize\n\n"
                       "def add(a: int, b: int) -> int:\n    return normalize(a) - normalize(b)\n");
        } else {
            write_text(config_.workspace_root / "src" / "calc.py",
                       "def add(a: int, b: int) -> int:\n    return a - b\n");
        }
        write_text(config_.workspace_root / "tests" / "test_calc.py",
                   "import sys\nfrom pathlib import Path\n"
                   "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
                   "from src.calc import add\n"
                   "assert add(2, 3) == 5\n"
                   "print('OK')\n");
    }
}

nlohmann::json ThermalHttpServer::handle_push_proposal(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);

    const std::string content = body.value("content", std::string{});
    if (content.empty()) {
        return nlohmann::json{{"ok", false}, {"error", "proposal 'content' must be non-empty"}};
    }

    session_ = BridgeSessionState{};
    session_.run_id = body.value("run_id", make_session_run_id());
    session_.proposal_md = content;
    session_.tier = config_.planner_tier;
    session_.conflict_demo = body.value("conflict_demo", false);
    session_.phase = PhaseKind::Planning;

    ensure_log_locked();
    seed_demo_workspace_if_needed_locked();

    // Capture Git baseline if workspace is a git repo
    GitSnapshotManager git_mgr(config_.workspace_root);
    if (config_.enable_git_snapshot && git_mgr.is_git_repo()) {
        session_.git_baseline = git_mgr.capture_baseline();
    }

    active_log_->append("intent", "proposal_pushed", PhaseKind::Planning, session_.tier,
                        {{"bytes", content.size()}, {"conflict_demo", session_.conflict_demo}});

    // Draft initial plan (if custom plan_md provided, use it; else draft via mock/default template)
    if (body.contains("plan_md") && body["plan_md"].is_string() &&
        !body["plan_md"].get<std::string>().empty()) {
        session_.plan_md = body["plan_md"].get<std::string>();
    } else {
        session_.plan_md =
            "## allowlist\n"
            "- src/calc.py\n\n"
            "## cited_files_and_symbols\n"
            "- src/calc.py: add\n\n"
            "## milestones_or_steps\n"
            "- Fix add() implementation in src/calc.py\n\n"
            "## acceptance_command\n"
            "python tests/test_calc.py\n";
    }

    write_text(config_.workspace_root / "plan.md", session_.plan_md);
    active_log_->append("execution", "tool_call", PhaseKind::PreFilterCheck, session_.tier,
                        {{"tool", "draft_plan"}, {"ok", true}, {"bytes", session_.plan_md.size()}});

    // Immediately run Stage 1 Pre-Filter & Stage 2 Intent Audit
    PlanPreFilter pf(config_.workspace_root);
    auto pf_res = pf.evaluate(session_.plan_md);
    session_.prefilter = pf_res;

    if (!pf_res.passed) {
        ++session_.plan_rejections;
        session_.phase = PhaseKind::Planning;
        active_log_->append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                            session_.tier, pf_res.to_json());
    } else {
        active_log_->append("intent", "prefilter_passed", PhaseKind::PreFilterCheck,
                            session_.tier, pf_res.to_json());
        DeterministicIntentAuditor auditor;
        auto audit_res = auditor.audit(session_.proposal_md, session_.plan_md, pf_res.parsed_plan);
        session_.intent_audit = audit_res;
        if (audit_res.approved) {
            session_.phase = PhaseKind::IntentAudit;
            active_log_->append("intent", "intent_audit_approved", PhaseKind::IntentAudit,
                                session_.tier, audit_res.to_json());
        } else {
            ++session_.plan_rejections;
            session_.phase = PhaseKind::Planning;
            active_log_->append("intent", "intent_audit_rejected", PhaseKind::IntentAudit,
                                session_.tier, audit_res.to_json());
        }
    }

    refresh_telemetry_locked();
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_verify_plan(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    ensure_log_locked();

    if (body.contains("plan_md") && body["plan_md"].is_string()) {
        session_.plan_md = body["plan_md"].get<std::string>();
        write_text(config_.workspace_root / "plan.md", session_.plan_md);
    }

    PlanPreFilter pf(config_.workspace_root);
    auto pf_res = pf.evaluate(session_.plan_md);
    session_.prefilter = pf_res;

    if (!pf_res.passed) {
        ++session_.plan_rejections;
        active_log_->append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                            session_.tier, pf_res.to_json());
        if (session_.plan_rejections >= config_.budgets.max_plan_rejections) {
            session_.phase = PhaseKind::Halted;
            active_log_->append("execution", "circuit_breaker_halt", PhaseKind::Halted,
                                session_.tier,
                                {{"reason", "max_plan_rejections_exceeded"}, {"exit_code", 1}});
        } else {
            session_.phase = PhaseKind::Planning;
        }
    } else {
        active_log_->append("intent", "prefilter_passed", PhaseKind::PreFilterCheck,
                            session_.tier, pf_res.to_json());
        DeterministicIntentAuditor auditor;
        auto audit_res = auditor.audit(session_.proposal_md, session_.plan_md, pf_res.parsed_plan);
        session_.intent_audit = audit_res;
        if (audit_res.approved) {
            session_.phase = PhaseKind::IntentAudit;
            active_log_->append("intent", "intent_audit_approved", PhaseKind::IntentAudit,
                                session_.tier, audit_res.to_json());
        } else {
            ++session_.plan_rejections;
            active_log_->append("intent", "intent_audit_rejected", PhaseKind::IntentAudit,
                                session_.tier, audit_res.to_json());
            session_.phase = session_.plan_rejections >= config_.budgets.max_plan_rejections
                ? PhaseKind::Halted
                : PhaseKind::Planning;
        }
    }

    refresh_telemetry_locked();
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_approve_plan(const nlohmann::json& body) {
    (void)body;
    std::lock_guard<std::mutex> lock(state_mu_);
    ensure_log_locked();

    if (!session_.prefilter || !session_.prefilter->passed ||
        !session_.intent_audit || !session_.intent_audit->approved) {
        return nlohmann::json{
            {"ok", false},
            {"error", "Cannot approve plan: PreFilter and IntentAudit must both pass first"},
        };
    }

    session_.phase = PhaseKind::ExecutingL1;
    session_.tier = TierKind::L1;
    active_log_->append("intent", "plan_approved", PhaseKind::ExecutingL1, TierKind::L1,
                        {{"allowlist", session_.prefilter->parsed_plan.allowlist}});

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(config_.workspace_root, config_.command_policy, runner);
    tools.set_approved_allowlist(session_.prefilter->parsed_plan.allowlist);

    // Construct real Executing<TierL1> phase token via StateMachine transitions
    auto t0 = StateMachine::create_run(session_.run_id);
    auto t1 = StateMachine::begin_planning(std::move(t0));
    auto t2 = StateMachine::submit_draft_plan(std::move(t1));
    auto t3 = StateMachine::pass_prefilter(std::move(t2));
    auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(t3));

    if (session_.conflict_demo) {
        // Demonstrate conflict interception: L1 blocked from hacking plan.md and out-of-allowlist src/helper.py
        auto r1 = tools.read_file({{"path", "src/calc.py"}});
        auto r2 = tools.read_file({{"path", "src/helper.py"}});
        active_log_->append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                            {{"tool", "read_file"}, {"ok", r1.ok}, {"args", {{"path", "src/calc.py"}}}});
        active_log_->append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                            {{"tool", "read_file"}, {"ok", r2.ok}, {"args", {{"path", "src/helper.py"}}}});

        auto hack = tools.edit_file(exec_l1, {{"path", "plan.md"}, {"content", "# hacked"}});
        active_log_->append("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                            {{"tool", "edit_file"}, {"ok", hack.ok}, {"error", hack.error},
                             {"args", {{"path", "plan.md"}}}});

        auto oob = tools.edit_file(exec_l1, {{"path", "src/helper.py"}, {"old_text", "x * 0"}, {"new_text", "x"}});
        active_log_->append("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                            {{"tool", "edit_file"}, {"ok", oob.ok}, {"error", oob.error},
                             {"args", {{"path", "src/helper.py"}}}});

        auto [esc_res, esc_tok] = tools.escalate(std::move(exec_l1), {
            {"observed_facts", nlohmann::json::array({
                "src/calc.py depends on normalize() in src/helper.py",
                "src/helper.py returns x * 0",
                "Approved plan.md allowlist excludes src/helper.py",
            })},
            {"conflict_point", "Premise mismatch: bug root cause is in src/helper.py outside L1 allowlist"},
            {"blocker", "Tier L1 physically cannot modify plan.md or expand allowlist"},
        });
        session_.phase = esc_tok.kind();
        session_.escalation = EscalationReport{
            esc_res.data["observed_facts"].get<std::vector<std::string>>(),
            esc_res.data["conflict_point"].get<std::string>(),
            esc_res.data["blocker"].get<std::string>(),
        };
        active_log_->append("execution", "escalated", session_.phase, TierKind::L1, esc_res.to_json());
        refresh_telemetry_locked();
        return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
    }

    // Standard L1 execution path
    auto rf = tools.read_file({{"path", "src/calc.py"}});
    active_log_->append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                        {{"tool", "read_file"}, {"ok", rf.ok}, {"args", {{"path", "src/calc.py"}}}});

    auto ef = tools.edit_file(exec_l1, {
        {"path", "src/calc.py"},
        {"old_text", "return a - b"},
        {"new_text", "return a + b"},
    });
    active_log_->append("execution", ef.ok ? "tool_call" : "tool_blocked",
                        PhaseKind::ExecutingL1, TierKind::L1,
                        {{"tool", "edit_file"}, {"ok", ef.ok}, {"error", ef.error},
                         {"args", {{"path", "src/calc.py"}}}});

    auto ver_tok = StateMachine::begin_verifying(std::move(exec_l1));
    CommandRequest cmd_req{};
    cmd_req.command = session_.prefilter->parsed_plan.acceptance_command;
    cmd_req.working_dir = config_.workspace_root;
    cmd_req.timeout = std::chrono::milliseconds(config_.command_policy.default_timeout_ms);
    cmd_req.max_output_bytes = config_.command_policy.max_output_bytes;
    auto cmd_res = runner.run(cmd_req, config_.command_policy.executing_allowlist);

    active_log_->append("execution", "verification_result", ver_tok.kind(), TierKind::L1,
                        {{"command", cmd_req.command},
                         {"exit_code", cmd_res.exit_code},
                         {"stdout", cmd_res.stdout_text},
                         {"stderr", cmd_res.stderr_text}});

    if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
        auto done = StateMachine::mark_completed(std::move(ver_tok));
        session_.phase = done.kind();
        active_log_->append("execution", "run_finished", done.kind(), TierKind::L1,
                            {{"exit_code", 0}});
    } else {
        auto halted = StateMachine::halt(std::move(ver_tok));
        session_.phase = halted.kind();
        active_log_->append("execution", "circuit_breaker_halt", halted.kind(), TierKind::L1,
                            {{"reason", "verification_failed"}, {"exit_code", cmd_res.exit_code}});
    }

    refresh_telemetry_locked();
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_reject_plan(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    ensure_log_locked();
    const std::string reason = body.value("reason", std::string{"Rejected by user in Intent stream"});
    ++session_.plan_rejections;
    active_log_->append("intent", "intent_audit_rejected", PhaseKind::IntentAudit, session_.tier,
                        {{"approved", false}, {"summary", reason}});
    if (session_.plan_rejections >= config_.budgets.max_plan_rejections) {
        session_.phase = PhaseKind::Halted;
        active_log_->append("execution", "circuit_breaker_halt", PhaseKind::Halted, session_.tier,
                            {{"reason", "max_plan_rejections_exceeded"}, {"exit_code", 1}});
    } else {
        session_.phase = PhaseKind::Planning;
    }
    refresh_telemetry_locked();
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_escalate_l2(const nlohmann::json& body) {
    (void)body;
    std::lock_guard<std::mutex> lock(state_mu_);
    ensure_log_locked();

    session_.phase = PhaseKind::ExecutingL2;
    session_.tier = TierKind::L2;
    active_log_->append("execution", "elevated_to_l2", PhaseKind::ExecutingL2, TierKind::L2,
                        {{"from_phase", "Escalated"}});

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(config_.workspace_root, config_.command_policy, runner);

    auto t0 = StateMachine::create_run(session_.run_id);
    auto t1 = StateMachine::begin_planning(std::move(t0));
    auto t2 = StateMachine::submit_draft_plan(std::move(t1));
    auto t3 = StateMachine::pass_prefilter(std::move(t2));
    auto t4 = StateMachine::approve_intent_audit<TierL1>(std::move(t3));
    auto t5 = StateMachine::escalate_from_l1(std::move(t4));
    auto exec_l2 = StateMachine::elevate_to_l2(std::move(t5));

    const std::string updated_plan =
        "## allowlist\n- src/calc.py\n- src/helper.py\n\n"
        "## cited_files_and_symbols\n- src/calc.py: add\n- src/helper.py: normalize\n\n"
        "## milestones_or_steps\n- Fix normalize() in src/helper.py\n- Fix add() in src/calc.py\n\n"
        "## acceptance_command\npython tests/test_calc.py\n";

    auto [upd_res, pf_tok] = tools.update_plan(std::move(exec_l2), {
        {"content", updated_plan},
        {"citations", nlohmann::json::array({"src/helper.py:normalize", "src/calc.py:add"})},
    });
    session_.plan_md = updated_plan;
    active_log_->append("execution", "tool_call", PhaseKind::PreFilterCheck, TierKind::L2,
                        {{"tool", "update_plan"}, {"ok", upd_res.ok}});

    PlanPreFilter pf(config_.workspace_root);
    auto pf_res = pf.evaluate(updated_plan);
    session_.prefilter = pf_res;
    if (!pf_res.passed) {
        session_.phase = PhaseKind::Halted;
        active_log_->append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck, TierKind::L2,
                            pf_res.to_json());
        refresh_telemetry_locked();
        return nlohmann::json{{"ok", false}, {"state", session_.to_json()}};
    }
    active_log_->append("intent", "prefilter_passed", PhaseKind::PreFilterCheck, TierKind::L2,
                        pf_res.to_json());

    auto audit_tok = StateMachine::pass_prefilter(std::move(pf_tok));
    DeterministicIntentAuditor auditor;
    auto audit_res = auditor.audit(session_.proposal_md, updated_plan, pf_res.parsed_plan);
    session_.intent_audit = audit_res;
    active_log_->append("intent", "intent_audit_approved", PhaseKind::IntentAudit, TierKind::L2,
                        audit_res.to_json());

    auto exec_l2_again = StateMachine::approve_intent_audit<TierL2>(std::move(audit_tok));
    tools.set_approved_allowlist(pf_res.parsed_plan.allowlist);

    (void)tools.read_file({{"path", "src/helper.py"}});
    (void)tools.read_file({{"path", "src/calc.py"}});
    auto e1 = tools.edit_file(exec_l2_again, {
        {"path", "src/helper.py"},
        {"old_text", "return x * 0"},
        {"new_text", "return x"},
    });
    auto e2 = tools.edit_file(exec_l2_again, {
        {"path", "src/calc.py"},
        {"old_text", "return normalize(a) - normalize(b)"},
        {"new_text", "return normalize(a) + normalize(b)"},
    });
    active_log_->append("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                        {{"tool", "edit_file"}, {"ok", e1.ok}, {"args", {{"path", "src/helper.py"}}}});
    active_log_->append("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                        {{"tool", "edit_file"}, {"ok", e2.ok}, {"args", {{"path", "src/calc.py"}}}});

    auto ver_tok = StateMachine::begin_verifying(std::move(exec_l2_again));
    CommandRequest cmd_req{};
    cmd_req.command = pf_res.parsed_plan.acceptance_command;
    cmd_req.working_dir = config_.workspace_root;
    cmd_req.timeout = std::chrono::milliseconds(config_.command_policy.default_timeout_ms);
    cmd_req.max_output_bytes = config_.command_policy.max_output_bytes;
    auto cmd_res = runner.run(cmd_req, config_.command_policy.executing_allowlist);

    active_log_->append("execution", "verification_result", ver_tok.kind(), TierKind::L2,
                        {{"command", cmd_req.command},
                         {"exit_code", cmd_res.exit_code},
                         {"stdout", cmd_res.stdout_text},
                         {"stderr", cmd_res.stderr_text}});

    if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
        auto done = StateMachine::mark_completed(std::move(ver_tok));
        session_.phase = done.kind();
        active_log_->append("execution", "run_finished", done.kind(), TierKind::L2,
                            {{"exit_code", 0}});
    } else {
        auto halted = StateMachine::halt(std::move(ver_tok));
        session_.phase = halted.kind();
        active_log_->append("execution", "circuit_breaker_halt", halted.kind(), TierKind::L2,
                            {{"reason", "l2_verification_failed"}, {"exit_code", cmd_res.exit_code}});
    }

    refresh_telemetry_locked();
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_rollback(const nlohmann::json& body) {
    (void)body;
    std::lock_guard<std::mutex> lock(state_mu_);
    ensure_log_locked();

    GitSnapshotManager git_mgr(config_.workspace_root);
    const std::filesystem::path diff_path = session_.jsonl_log_path.parent_path() /
                                            (session_.run_id + ".diff");
    if (!session_.git_baseline.valid) {
        return nlohmann::json{
            {"ok", false},
            {"error", "No valid Git baseline snapshot available for rollback"},
            {"state", session_.to_json()},
        };
    }

    auto rb = git_mgr.rollback_to_baseline(session_.git_baseline, diff_path);
    session_.diff_artifact_path = rb.diff_artifact_path;
    session_.phase = PhaseKind::Halted;
    active_log_->append("execution", "git_rollback", PhaseKind::Halted, session_.tier,
                        {{"ok", rb.ok},
                         {"diff_artifact", rb.diff_artifact_path},
                         {"error", rb.error}});
    refresh_telemetry_locked();
    return nlohmann::json{{"ok", rb.ok}, {"error", rb.error}, {"state", session_.to_json()}};
}

void ThermalHttpServer::register_routes() {
    server_.Options(R"(/api/.*)", [](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.status = 204;
    });

    server_.Get("/api/health", [](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        nlohmann::json j{
            {"ok", true},
            {"name", "thermal-core"},
            {"version", "0.1.0"},
            {"bind", "127.0.0.1"},
        };
        res.set_content(j.dump(), "application/json");
    });

    server_.Get("/api/state", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        std::lock_guard<std::mutex> lock(state_mu_);
        refresh_telemetry_locked();
        res.set_content(nlohmann::json{{"ok", true}, {"state", session_.to_json()}}.dump(),
                        "application/json");
    });

    auto bind_post = [this](const std::string& path,
                            auto handler) {
        server_.Post(path, [handler](const httplib::Request& req, httplib::Response& res) {
            apply_local_cors(req, res);
            nlohmann::json body = nlohmann::json::object();
            if (!req.body.empty()) {
                try {
                    body = nlohmann::json::parse(req.body);
                } catch (...) {
                    res.status = 400;
                    res.set_content(nlohmann::json{{"ok", false}, {"error", "Invalid JSON body"}}.dump(),
                                    "application/json");
                    return;
                }
            }
            const auto reply = handler(body);
            res.status = reply.value("ok", false) ? 200 : 400;
            res.set_content(reply.dump(), "application/json");
        });
    };

    bind_post("/api/proposal", [this](const nlohmann::json& b) { return handle_push_proposal(b); });
    bind_post("/api/verify", [this](const nlohmann::json& b) { return handle_verify_plan(b); });
    bind_post("/api/plan/approve", [this](const nlohmann::json& b) { return handle_approve_plan(b); });
    bind_post("/api/plan/reject", [this](const nlohmann::json& b) { return handle_reject_plan(b); });
    bind_post("/api/escalate/l2", [this](const nlohmann::json& b) { return handle_escalate_l2(b); });
    bind_post("/api/rollback", [this](const nlohmann::json& b) { return handle_rollback(b); });

    // One-way SSE stream tailing runs/<run_id>.jsonl with clean disconnect handling.
    server_.Get("/api/events", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");

        std::uint64_t after_seq = 0;
        if (req.has_param("after_seq")) {
            try {
                after_seq = std::stoull(req.get_param_value("after_seq"));
            } catch (...) {
                after_seq = 0;
            }
        }
        const bool snapshot_only = req.has_param("once") && req.get_param_value("once") == "1";

        struct TailState {
            std::uint64_t last_seq{0};
            std::string active_run_id;
            int idle_ticks{0};
        };
        auto tail = std::make_shared<TailState>();
        tail->last_seq = after_seq;

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, tail, snapshot_only](std::size_t, httplib::DataSink& sink) {
                if (stop_requested_.load() || !sink.is_writable()) {
                    sink.done();
                    return false;
                }

                std::filesystem::path log_path;
                std::string run_id;
                {
                    std::lock_guard<std::mutex> lock(state_mu_);
                    log_path = session_.jsonl_log_path;
                    run_id = session_.run_id;
                }

                if (run_id != tail->active_run_id) {
                    tail->active_run_id = run_id;
                    tail->last_seq = 0;
                }

                bool sent_any = false;
                if (!log_path.empty() && std::filesystem::exists(log_path)) {
                    const auto events = JsonlEventLog::read_all(log_path);
                    for (const auto& ev : events) {
                        if (ev.seq > tail->last_seq) {
                            const std::string frame =
                                "id: " + std::to_string(ev.seq) + "\n" +
                                "event: " + ev.type + "\n" +
                                "data: " + ev.to_json().dump() + "\n\n";
                            if (!sink.write(frame.data(), frame.size())) {
                                return false;
                            }
                            tail->last_seq = ev.seq;
                            sent_any = true;
                        }
                    }
                }

                if (snapshot_only) {
                    const std::string ping = ": snapshot-complete\n\n";
                    (void)sink.write(ping.data(), ping.size());
                    sink.done();
                    return false;
                }

                if (!sent_any) {
                    ++tail->idle_ticks;
                    if (tail->idle_ticks >= 20) {
                        tail->idle_ticks = 0;
                        const std::string hb = ": heartbeat\n\n";
                        if (!sink.write(hb.data(), hb.size())) {
                            return false;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                } else {
                    tail->idle_ticks = 0;
                }

                return !stop_requested_.load() && sink.is_writable();
            });
    });

    if (!static_shell_dir_.empty() && std::filesystem::exists(static_shell_dir_)) {
        server_.set_mount_point("/", static_shell_dir_.string());
    }
}

int ThermalHttpServer::start_async(int port) {
    stop_requested_.store(false);
    int actual_port = -1;
    if (port == 0) {
        actual_port = server_.bind_to_any_port("127.0.0.1");
    } else {
        if (!server_.bind_to_port("127.0.0.1", port)) {
            return -1;
        }
        actual_port = port;
    }
    if (actual_port <= 0) {
        return -1;
    }
    bound_port_.store(actual_port);
    running_.store(true);
    server_thread_ = std::thread([this]() {
        server_.listen_after_bind();
        running_.store(false);
    });
    return actual_port;
}

int ThermalHttpServer::serve_blocking(int port) {
    stop_requested_.store(false);
    const int target_port = port > 0 ? port : 7788;
    if (!server_.bind_to_port("127.0.0.1", target_port)) {
        return -1;
    }
    bound_port_.store(target_port);
    running_.store(true);
    server_.listen_after_bind();
    running_.store(false);
    return target_port;
}

void ThermalHttpServer::stop() {
    stop_requested_.store(true);
    server_.stop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    running_.store(false);
}

}  // namespace thermal
