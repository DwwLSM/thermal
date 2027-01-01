#include "thermal/http_server.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "thermal/circuit_breaker.hpp"
#include "thermal/prompts.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tools.hpp"

namespace thermal {

namespace {

std::string make_session_run_id() {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    return "srv-" + std::to_string(ms);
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

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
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

nlohmann::json planning_tools_schema() {
    return nlohmann::json::array({
        {{"type", "function"},
         {"function",
          {{"name", "read_file"},
           {"description", "Read a file inside workspace and record its SHA-256 hash."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"path"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "search_repo"},
           {"description", "Search text inside workspace files."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"query", {{"type", "string"}}}, {"path", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"query"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "run_cmd"},
           {"description", "Run an allowlisted read-only command during Planning."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"command", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"command"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "draft_plan"},
           {"description",
            "Write plan.md with sections: ## allowlist, ## cited_files_and_symbols, "
            "## milestones_or_steps, ## acceptance_command."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"content", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"content"})}}}}}},
    });
}

nlohmann::json executing_tools_schema(TierKind tier) {
    auto arr = nlohmann::json::array({
        {{"type", "function"},
         {"function",
          {{"name", "read_file"},
           {"description", "Read a file inside workspace (required before edit_file)."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"path"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "search_repo"},
           {"description", "Search text inside workspace files."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"query", {{"type", "string"}}}, {"path", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"query"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "edit_file"},
           {"description", "Edit an allowlisted file after reading it (old_text+new_text or content)."},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"path", {{"type", "string"}}},
               {"old_text", {{"type", "string"}}},
               {"new_text", {{"type", "string"}}},
               {"content", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"path"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "run_cmd"},
           {"description", "Run an allowlisted command inside workspace."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"command", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"command"})}}}}}},
    });
    if (tier == TierKind::L1) {
        arr.push_back({{"type", "function"},
                       {"function",
                        {{"name", "escalate"},
                         {"description", "Escalate a premise conflict or allowlist blocker to Tier L2."},
                         {"parameters",
                          {{"type", "object"},
                           {"properties",
                            {{"observed_facts",
                              {{"type", "array"}, {"items", {{"type", "string"}}}}},
                             {"conflict_point", {{"type", "string"}}},
                             {"blocker", {{"type", "string"}}}}},
                           {"required",
                            nlohmann::json::array({"observed_facts", "conflict_point", "blocker"})}}}}}});
    } else {
        arr.push_back({{"type", "function"},
                       {"function",
                        {{"name", "update_plan"},
                         {"description", "Update plan.md with grounded citations and reset verification."},
                         {"parameters",
                          {{"type", "object"},
                           {"properties",
                            {{"content", {{"type", "string"}}},
                             {"citations", {{"type", "array"}, {"items", {{"type", "string"}}}}}}},
                           {"required", nlohmann::json::array({"content", "citations"})}}}}}});
    }
    return arr;
}

std::optional<std::string> extract_proposal_block(const std::string& assistant_text) {
    // Look for fenced ```markdown ... ``` or ```proposal ... ``` block containing a heading
    const std::vector<std::string> fences = {"```proposal", "```markdown", "```md"};
    for (const auto& f : fences) {
        const auto pos = assistant_text.find(f);
        if (pos != std::string::npos) {
            const auto line_end = assistant_text.find('\n', pos);
            if (line_end == std::string::npos) continue;
            const auto close = assistant_text.find("```", line_end + 1);
            if (close != std::string::npos && close > line_end + 1) {
                return assistant_text.substr(line_end + 1, close - (line_end + 1));
            }
        }
    }
    if (assistant_text.find("# Proposal") != std::string::npos &&
        (assistant_text.find("## Objective") != std::string::npos ||
         assistant_text.find("## Non-Goals") != std::string::npos)) {
        return assistant_text;
    }
    return std::nullopt;
}

}  // namespace

nlohmann::json WorkspaceInfo::to_json() const {
    return nlohmann::json{
        {"path", path},
        {"exists", exists},
        {"is_git_repo", is_git_repo},
        {"is_clean", is_clean},
        {"branch", branch},
    };
}

nlohmann::json IntentChatMessage::to_json() const {
    return nlohmann::json{
        {"role", role},
        {"content", content},
        {"ts", ts},
    };
}

nlohmann::json BridgeSessionState::to_json() const {
    nlohmann::json msgs = nlohmann::json::array();
    for (const auto& m : intent_messages) {
        msgs.push_back(m.to_json());
    }
    nlohmann::json j{
        {"run_id", run_id},
        {"phase", std::string(to_string(phase))},
        {"tier", std::string(to_string(tier))},
        {"busy", busy},
        {"status_message", status_message},
        {"proposal_md", proposal_md},
        {"plan_md", plan_md},
        {"diff_preview", diff_preview},
        {"jsonl_log_path", jsonl_log_path.generic_string()},
        {"diff_artifact_path", diff_artifact_path.generic_string()},
        {"plan_rejections", plan_rejections},
        {"conflict_demo", conflict_demo},
        {"mock_mode", mock_mode},
        {"can_rollback", git_baseline.valid},
        {"workspace", workspace.to_json()},
        {"intent_messages", std::move(msgs)},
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

ThermalHttpServer::ThermalHttpServer(
    RunConfig config,
    std::filesystem::path static_shell_dir,
    std::filesystem::path user_config_path)
    : config_(std::move(config)),
      user_config_path_(std::move(user_config_path)),
      static_shell_dir_(std::move(static_shell_dir)) {
    // Load persisted OS user settings (if present) without clobbering explicit CLI overrides.
    const bool had_user_file = std::filesystem::exists(user_config_path_);
    settings_ = UserSettings::load(user_config_path_);
    if (had_user_file) {
        const auto explicit_ws = config_.workspace_root;
        const bool explicit_mock = config_.mock_mode;
        config_ = settings_.to_run_config(config_);
        if (explicit_mock) {
            config_.mock_mode = true;
        }
        if (settings_.workspace_path.empty() && !explicit_ws.empty()) {
            config_.workspace_root = explicit_ws;
        }
    } else {
        settings_.l1 = config_.l1;
        settings_.l2 = config_.l2;
        settings_.planner_tier = config_.planner_tier;
        settings_.mock_mode = config_.mock_mode;
        if (!config_.workspace_root.empty()) {
            settings_.workspace_path = config_.workspace_root.generic_string();
        }
    }

    session_.mock_mode = config_.mock_mode;
    session_.tier = config_.planner_tier;
    refresh_workspace_info_locked();
    register_routes();
}

ThermalHttpServer::~ThermalHttpServer() {
    stop();
}

WorkspaceInfo ThermalHttpServer::inspect_workspace(const std::filesystem::path& dir) const {
    WorkspaceInfo info{};
    if (dir.empty()) return info;

    std::error_code ec;
    const bool exists = std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec);
    info.exists = exists;
    if (!exists) {
        info.path = dir.generic_string();
        return info;
    }

    const auto canonical = std::filesystem::weakly_canonical(dir, ec);
    info.path = (ec ? dir : canonical).generic_string();

    GitSnapshotManager git_mgr(ec ? dir : canonical);
    info.is_git_repo = git_mgr.is_git_repo();
    if (info.is_git_repo) {
        auto snap = git_mgr.capture_baseline();
        info.is_clean = snap.was_clean;
        info.branch = snap.branch;
    }
    return info;
}

std::string ThermalHttpServer::summarize_workspace_files(const std::filesystem::path& dir) const {
    std::ostringstream oss;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return "(workspace does not exist)";
    int count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        const auto name = entry.path().filename().string();
        if (name == ".git" || name == "node_modules" || name == "build" || name == "runs") continue;
        oss << "- " << name << (entry.is_directory(ec) ? "/" : "") << "\n";
        if (++count >= 40) {
            oss << "- ...\n";
            break;
        }
    }
    return oss.str();
}

std::string ThermalHttpServer::capture_git_diff_preview(const std::filesystem::path& dir) const {
    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    CommandRequest req{};
    req.command = "git diff HEAD";
    req.working_dir = dir;
    req.timeout = std::chrono::milliseconds(5000);
    req.max_output_bytes = 16384;
    const auto res = runner.run(req, {"git"});
    return res.allowed ? res.stdout_text : std::string{};
}

void ThermalHttpServer::refresh_workspace_info_locked() {
    session_.workspace = inspect_workspace(config_.workspace_root);
}

void ThermalHttpServer::ensure_log_locked() {
    if (session_.run_id.empty()) {
        session_.run_id = make_session_run_id();
    }
    const std::filesystem::path runs_root = config_.runs_dir.is_absolute()
        ? config_.runs_dir
        : (config_.workspace_root / config_.runs_dir);
    std::error_code ec;
    std::filesystem::create_directories(runs_root, ec);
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
    if (!session_.mock_mode) return;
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

void ThermalHttpServer::join_worker_if_finished() {
    std::lock_guard<std::mutex> wl(worker_mu_);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void ThermalHttpServer::launch_or_run(bool async, std::function<void()> task) {
    if (!async) {
        task();
        return;
    }
    std::lock_guard<std::mutex> wl(worker_mu_);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    worker_thread_ = std::thread(std::move(task));
}

nlohmann::json ThermalHttpServer::handle_get_config() {
    std::lock_guard<std::mutex> lock(state_mu_);
    refresh_workspace_info_locked();
    return nlohmann::json{
        {"ok", true},
        {"config", settings_.to_masked_json()},
        {"workspace", session_.workspace.to_json()},
    };
}

nlohmann::json ThermalHttpServer::handle_post_config(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!body.is_object()) {
        return nlohmann::json{{"ok", false}, {"error", "Config payload must be a JSON object"}};
    }

    settings_.apply_update_json(body);
    const bool saved = settings_.save(user_config_path_);
    config_ = settings_.to_run_config(config_);
    session_.mock_mode = config_.mock_mode;
    session_.tier = config_.planner_tier;
    refresh_workspace_info_locked();

    return nlohmann::json{
        {"ok", saved},
        {"error", saved ? std::string{} : "Failed to save user settings to " + user_config_path_.string()},
        {"config", settings_.to_masked_json()},
        {"workspace", session_.workspace.to_json()},
    };
}

nlohmann::json ThermalHttpServer::handle_test_config(const nlohmann::json& body) {
    EndpointConfig target{};
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        UserSettings draft = settings_;
        if (body.is_object()) {
            draft.apply_update_json(body);
        }
        const std::string tier_sel = body.is_object() ? body.value("tier", std::string{"l2"}) : "l2";
        target = (tier_sel == "l1" || tier_sel == "L1") ? draft.l1 : draft.l2;
        target.timeout_ms = std::min(target.timeout_ms, 15000);
    }

    LlmRequest req{};
    req.max_tokens = 12;
    req.temperature = 0.0;
    req.messages = {
        ChatMessage{"user", "Reply with OK", "", "", nlohmann::json::array()},
    };

    OpenAiCompatClient client;
    const auto resp = client.chat_complete(target, req);

    return nlohmann::json{
        {"ok", resp.ok},
        {"http_status", resp.http_status},
        {"latency_ms", resp.latency_ms},
        {"model", target.model},
        {"base_url", target.base_url},
        {"reply_preview", resp.content.substr(0, 120)},
        {"error", resp.error},
    };
}

nlohmann::json ThermalHttpServer::handle_post_workspace(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    const std::string raw_path = body.value("path", std::string{});
    if (raw_path.empty()) {
        return nlohmann::json{{"ok", false}, {"error", "Workspace 'path' is required"}};
    }

    const auto info = inspect_workspace(std::filesystem::path(raw_path));
    if (!info.exists) {
        return nlohmann::json{
            {"ok", false},
            {"error", "Directory does not exist: " + raw_path},
            {"workspace", info.to_json()},
        };
    }

    settings_.workspace_path = info.path;
    settings_.record_recent_workspace(info.path);
    (void)settings_.save(user_config_path_);
    config_.workspace_root = std::filesystem::path(info.path);
    session_.workspace = info;

    return nlohmann::json{
        {"ok", true},
        {"workspace", info.to_json()},
        {"recent_workspaces", settings_.recent_workspaces},
    };
}

nlohmann::json ThermalHttpServer::handle_browse_workspace(const nlohmann::json& body) {
    std::string initial;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        initial = body.value("initial_dir", settings_.workspace_path);
    }
    const auto picked = browse_for_workspace_folder(initial);
    if (!picked.supported) {
        return nlohmann::json{
            {"ok", false},
            {"supported", false},
            {"error", picked.error},
        };
    }
    if (!picked.selected) {
        return nlohmann::json{
            {"ok", true},
            {"supported", true},
            {"cancelled", true},
            {"error", picked.error},
        };
    }
    auto set_reply = handle_post_workspace(nlohmann::json{{"path", picked.path}});
    set_reply["supported"] = true;
    set_reply["cancelled"] = false;
    return set_reply;
}

nlohmann::json ThermalHttpServer::handle_intent_chat(const nlohmann::json& body) {
    const std::string user_msg = body.value("message", std::string{});
    const bool reset = body.value("reset", false);
    const bool generate_proposal = body.value("generate_proposal", false);

    if (user_msg.empty() && !generate_proposal) {
        return nlohmann::json{{"ok", false}, {"error", "Chat 'message' must be non-empty"}};
    }

    EndpointConfig endpoint{};
    std::vector<IntentChatMessage> history;
    std::filesystem::path ws_root;
    std::string current_proposal;
    bool mock_mode = false;

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (reset) {
            session_.intent_messages.clear();
        }
        ensure_log_locked();
        const std::string effective_msg = user_msg.empty()
            ? "Synthesize our discussion into a crisp proposal.md with ## Objective, ## Invariants, and ## Non-Goals inside a ```markdown block."
            : user_msg;
        session_.intent_messages.push_back(IntentChatMessage{"user", effective_msg, utc_now_iso()});
        history = session_.intent_messages;
        endpoint = config_.l2;
        ws_root = config_.workspace_root;
        current_proposal = session_.proposal_md;
        mock_mode = session_.mock_mode;
    }

    const std::string ws_summary = summarize_workspace_files(ws_root);
    std::string reply_text;
    std::uint64_t tok_in = 0;
    std::uint64_t tok_out = 0;
    std::int64_t latency_ms = 0;
    bool ok = true;
    std::string error_msg;

    if (mock_mode) {
        reply_text =
            "Scoped request against workspace `" + ws_root.filename().string() + "`.\n\n"
            "```markdown\n"
            "# Proposal\n\n"
            "## Objective\n" +
            history.back().content +
            "\n\n## Invariants\n"
            "- Preserve existing public interfaces and passing tests.\n\n"
            "## Non-Goals\n"
            "- Do not modify `proposal.md` or unrelated modules.\n"
            "```";
        tok_in = 95;
        tok_out = 65;
        latency_ms = 10;
    } else {
        LlmRequest req{};
        req.max_tokens = 1536;
        req.temperature = 0.2;
        std::string sys_prompt =
            "You are Thermal's Intent collaborator. Help the user scope coding tasks cleanly and concisely.\n"
            "Workspace root: " + ws_root.generic_string() + "\nTop-level files:\n" + ws_summary +
            "\nWhen the user asks to generate or refine proposal.md (or when scope is clear), "
            "output a clean ```markdown block starting with `# Proposal` containing "
            "`## Objective`, `## Invariants`, and `## Non-Goals`.";
        if (!current_proposal.empty()) {
            sys_prompt += "\nCurrent proposal.md draft:\n" + current_proposal;
        }
        req.messages.push_back(ChatMessage{"developer", sys_prompt, "", "", nlohmann::json::array()});
        for (const auto& m : history) {
            req.messages.push_back(ChatMessage{m.role, m.content, "", "", nlohmann::json::array()});
        }
        if (generate_proposal) {
            req.messages.push_back(ChatMessage{
                "user",
                "Now produce the complete proposal.md in a ```markdown fenced block.",
                "", "", nlohmann::json::array()});
        }

        OpenAiCompatClient client;
        const auto resp = client.chat_complete(endpoint, req);
        ok = resp.ok;
        reply_text = resp.content;
        tok_in = resp.tokens_in;
        tok_out = resp.tokens_out;
        latency_ms = resp.latency_ms;
        error_msg = resp.error;
    }

    std::lock_guard<std::mutex> lock(state_mu_);
    if (!ok) {
        active_log_->append("intent", "intent_chat_error", session_.phase, TierKind::L2,
                            {{"error", error_msg}, {"latency_ms", latency_ms}});
        refresh_telemetry_locked();
        return nlohmann::json{
            {"ok", false},
            {"error", error_msg},
            {"state", session_.to_json()},
        };
    }

    session_.intent_messages.push_back(IntentChatMessage{"assistant", reply_text, utc_now_iso()});
    bool proposal_updated = false;
    if (auto extracted = extract_proposal_block(reply_text)) {
        session_.proposal_md = *extracted;
        proposal_updated = true;
    }

    active_log_->append("intent", "intent_chat_turn", session_.phase, TierKind::L2,
                        {{"tokens_in", tok_in},
                         {"tokens_out", tok_out},
                         {"latency_ms", latency_ms},
                         {"proposal_updated", proposal_updated},
                         {"preview", reply_text.substr(0, 200)}});
    refresh_telemetry_locked();

    return nlohmann::json{
        {"ok", true},
        {"reply", reply_text},
        {"proposal_updated", proposal_updated},
        {"state", session_.to_json()},
    };
}

void ThermalHttpServer::run_planning_and_verification(
    std::string run_id,
    std::string proposal_md,
    std::string explicit_plan_md,
    bool conflict_demo,
    bool mock_mode) {
    RunConfig local_cfg{};
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        local_cfg = config_;
    }

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    PlanPreFilter prefilter(local_cfg.workspace_root);
    OpenAiCompatClient real_client;

    auto set_status = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lock(state_mu_);
        session_.status_message = msg;
    };

    auto append_ev = [&](const std::string& stream, const std::string& type, PhaseKind phase,
                         std::optional<TierKind> tier, nlohmann::json payload) {
        std::lock_guard<std::mutex> lock(state_mu_);
        ensure_log_locked();
        active_log_->append(stream, type, phase, tier, std::move(payload));
        refresh_telemetry_locked();
    };

    std::string drafted_plan;

    if (!explicit_plan_md.empty()) {
        drafted_plan = explicit_plan_md;
        write_text(local_cfg.workspace_root / "plan.md", drafted_plan);
        append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, local_cfg.planner_tier,
                  {{"tool", "draft_plan"}, {"ok", true}, {"bytes", drafted_plan.size()}});
    } else if (mock_mode) {
        (void)conflict_demo;
        drafted_plan =
            "## allowlist\n- src/calc.py\n\n"
            "## cited_files_and_symbols\n- src/calc.py: add\n\n"
            "## milestones_or_steps\n- Fix add() implementation in src/calc.py\n\n"
            "## acceptance_command\npython tests/test_calc.py\n";
        write_text(local_cfg.workspace_root / "plan.md", drafted_plan);
        append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, local_cfg.planner_tier,
                  {{"tool", "draft_plan"}, {"ok", true}, {"bytes", drafted_plan.size()}});
    } else {
        // Real LLM Planning loop inspecting the actual workspace repo and calling draft_plan
        set_status("Planner inspecting workspace and drafting plan.md...");
        const EndpointConfig& planner_ep =
            local_cfg.planner_tier == TierKind::L2 ? local_cfg.l2 : local_cfg.l1;

        auto idle_tok = StateMachine::create_run(run_id);
        auto planning_tok = StateMachine::begin_planning(std::move(idle_tok));

        std::vector<ChatMessage> msgs{
            ChatMessage{
                "developer",
                std::string(local_cfg.planner_tier == TierKind::L2 ? kL2SystemPrompt : kL1SystemPrompt) +
                    "\nWhen calling draft_plan, plan.md MUST contain markdown sections: "
                    "## allowlist, ## cited_files_and_symbols (format: `- path/file: symbol`), "
                    "## milestones_or_steps, and ## acceptance_command.",
                "", "", nlohmann::json::array()},
            ChatMessage{
                "user",
                "[PHASE:PLANNING]\nWorkspace top-level:\n" +
                    summarize_workspace_files(local_cfg.workspace_root) +
                    "\nInspect files with read_file/search_repo and call draft_plan.\n\n" + proposal_md,
                "", "", nlohmann::json::array()},
        };

        CircuitBreaker cb(local_cfg.budgets);
        bool plan_drafted = false;
        while (!plan_drafted && !stop_requested_.load()) {
            auto st = cb.check();
            if (st.tripped) {
                append_ev("execution", "circuit_breaker_halt", PhaseKind::Halted,
                          local_cfg.planner_tier, {{"reason", st.reason}, {"detail", st.detail}, {"exit_code", 1}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = PhaseKind::Halted;
                session_.busy = false;
                session_.status_message = st.detail;
                refresh_telemetry_locked();
                return;
            }

            LlmRequest req{};
            req.messages = msgs;
            req.tools = planning_tools_schema();
            const auto resp = real_client.chat_complete(planner_ep, req);
            cb.record_iteration(resp.tokens_in, resp.tokens_out);
            append_ev("execution", "llm_turn", PhaseKind::Planning, local_cfg.planner_tier,
                      {{"tokens_in", resp.tokens_in},
                       {"tokens_out", resp.tokens_out},
                       {"latency_ms", resp.latency_ms},
                       {"tool_calls", resp.tool_calls.size()}});

            if (!resp.ok) {
                append_ev("execution", "circuit_breaker_halt", PhaseKind::Halted,
                          local_cfg.planner_tier, {{"reason", "llm_error"}, {"detail", resp.error}, {"exit_code", 1}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = PhaseKind::Halted;
                session_.busy = false;
                session_.status_message = resp.error;
                refresh_telemetry_locked();
                return;
            }

            if (resp.tool_calls.empty()) {
                msgs.push_back(ChatMessage{"assistant", resp.content, "", "", nlohmann::json::array()});
                msgs.push_back(ChatMessage{
                    "user",
                    "Call the draft_plan tool with the required sections to proceed.",
                    "", "", nlohmann::json::array()});
                continue;
            }

            nlohmann::json assistant_tcs = nlohmann::json::array();
            for (const auto& tc : resp.tool_calls) {
                assistant_tcs.push_back({
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", {{"name", tc.name}, {"arguments", tc.arguments.dump()}}},
                });
            }
            msgs.push_back(ChatMessage{"assistant", resp.content, "", "", std::move(assistant_tcs)});

            for (const auto& tc : resp.tool_calls) {
                if (tc.name == "read_file") {
                    auto tr = tools.read_file(tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
                } else if (tc.name == "search_repo") {
                    auto tr = tools.search_repo(tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
                } else if (tc.name == "run_cmd") {
                    auto tr = tools.run_cmd_planning(planning_tok, tc.arguments);
                    append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::Planning,
                              local_cfg.planner_tier,
                              {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
                } else if (tc.name == "draft_plan") {
                    auto [tr, pf_tok] = tools.draft_plan(std::move(planning_tok), tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, local_cfg.planner_tier,
                              {{"tool", "draft_plan"}, {"ok", tr.ok}, {"error", tr.error}});
                    drafted_plan = read_text(local_cfg.workspace_root / "plan.md");
                    auto pf_res = prefilter.evaluate(drafted_plan);
                    if (!pf_res.passed) {
                        cb.record_plan_rejection();
                        append_ev("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                                  local_cfg.planner_tier, pf_res.to_json());
                        {
                            std::lock_guard<std::mutex> lock(state_mu_);
                            ++session_.plan_rejections;
                            session_.plan_md = drafted_plan;
                            session_.prefilter = pf_res;
                        }
                        planning_tok = StateMachine::reject_prefilter(std::move(pf_tok));
                        msgs.push_back(ChatMessage{
                            "tool",
                            ToolResult::failure("PreFilter rejected plan.md: " + pf_res.to_json().dump()).to_json().dump(),
                            tc.id, "draft_plan", {}});
                        break;
                    }
                    plan_drafted = true;
                    break;
                } else {
                    append_ev("execution", "tool_blocked", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", tc.name}, {"reason", "Disallowed in Planning phase"}});
                    msgs.push_back(ChatMessage{
                        "tool", ToolResult::failure("Tool not allowed in Planning").to_json().dump(),
                        tc.id, tc.name, {}});
                }
            }
        }
    }

    // Stage 1 Pre-Filter + Stage 2 Intent Audit
    set_status("Running Stage 1 Pre-Filter and Stage 2 Intent Audit...");
    auto pf_res = prefilter.evaluate(drafted_plan);
    std::optional<IntentAuditResult> audit_res_opt;
    PhaseKind next_phase = PhaseKind::Planning;

    if (!pf_res.passed) {
        append_ev("intent", "prefilter_rejected", PhaseKind::PreFilterCheck,
                  local_cfg.planner_tier, pf_res.to_json());
        std::lock_guard<std::mutex> lock(state_mu_);
        ++session_.plan_rejections;
        next_phase = session_.plan_rejections >= local_cfg.budgets.max_plan_rejections
            ? PhaseKind::Halted
            : PhaseKind::Planning;
    } else {
        append_ev("intent", "prefilter_passed", PhaseKind::PreFilterCheck,
                  local_cfg.planner_tier, pf_res.to_json());
        DeterministicIntentAuditor det_auditor;
        LlmIntentAuditor llm_auditor(real_client, local_cfg.l2);
        auto audit_res = mock_mode
            ? det_auditor.audit(proposal_md, drafted_plan, pf_res.parsed_plan)
            : llm_auditor.audit(proposal_md, drafted_plan, pf_res.parsed_plan);
        audit_res_opt = audit_res;
        if (audit_res.approved) {
            next_phase = PhaseKind::IntentAudit;
            append_ev("intent", "intent_audit_approved", PhaseKind::IntentAudit,
                      local_cfg.planner_tier, audit_res.to_json());
        } else {
            append_ev("intent", "intent_audit_rejected", PhaseKind::IntentAudit,
                      local_cfg.planner_tier, audit_res.to_json());
            std::lock_guard<std::mutex> lock(state_mu_);
            ++session_.plan_rejections;
            next_phase = session_.plan_rejections >= local_cfg.budgets.max_plan_rejections
                ? PhaseKind::Halted
                : PhaseKind::Planning;
        }
    }

    std::lock_guard<std::mutex> lock(state_mu_);
    session_.plan_md = drafted_plan;
    session_.prefilter = pf_res;
    session_.intent_audit = audit_res_opt;
    session_.phase = next_phase;
    session_.busy = false;
    session_.status_message = next_phase == PhaseKind::IntentAudit
        ? "Plan verified. Ready for user approval."
        : "Plan rejected by verification gate.";
    refresh_telemetry_locked();
}

void ThermalHttpServer::run_l1_execution(std::string run_id, bool conflict_demo, bool mock_mode) {
    RunConfig local_cfg{};
    ParsedPlan approved_plan{};
    std::string plan_md;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        local_cfg = config_;
        approved_plan = session_.prefilter->parsed_plan;
        plan_md = session_.plan_md;
    }

    auto append_ev = [&](const std::string& stream, const std::string& type, PhaseKind phase,
                         std::optional<TierKind> tier, nlohmann::json payload) {
        std::lock_guard<std::mutex> lock(state_mu_);
        ensure_log_locked();
        active_log_->append(stream, type, phase, tier, std::move(payload));
        refresh_telemetry_locked();
    };

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    tools.set_approved_allowlist(approved_plan.allowlist);

    auto t0 = StateMachine::create_run(run_id);
    auto t1 = StateMachine::begin_planning(std::move(t0));
    auto t2 = StateMachine::submit_draft_plan(std::move(t1));
    auto t3 = StateMachine::pass_prefilter(std::move(t2));
    auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(t3));

    if (mock_mode) {
        if (conflict_demo) {
            auto r1 = tools.read_file({{"path", "src/calc.py"}});
            auto r2 = tools.read_file({{"path", "src/helper.py"}});
            append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                      {{"tool", "read_file"}, {"ok", r1.ok}, {"args", {{"path", "src/calc.py"}}}});
            append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                      {{"tool", "read_file"}, {"ok", r2.ok}, {"args", {{"path", "src/helper.py"}}}});

            auto hack = tools.edit_file(exec_l1, {{"path", "plan.md"}, {"content", "# hacked"}});
            append_ev("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                      {{"tool", "edit_file"}, {"ok", hack.ok}, {"error", hack.error},
                       {"args", {{"path", "plan.md"}}}});

            auto oob = tools.edit_file(exec_l1, {{"path", "src/helper.py"}, {"old_text", "x * 0"}, {"new_text", "x"}});
            append_ev("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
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
            append_ev("execution", "escalated", esc_tok.kind(), TierKind::L1, esc_res.to_json());
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = esc_tok.kind();
            session_.escalation = EscalationReport{
                esc_res.data["observed_facts"].get<std::vector<std::string>>(),
                esc_res.data["conflict_point"].get<std::string>(),
                esc_res.data["blocker"].get<std::string>(),
            };
            session_.diff_preview = capture_git_diff_preview(local_cfg.workspace_root);
            session_.busy = false;
            session_.status_message = "L1 escalated premise conflict; ready for L2 elevation.";
            refresh_telemetry_locked();
            return;
        }

        auto rf = tools.read_file({{"path", "src/calc.py"}});
        append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                  {{"tool", "read_file"}, {"ok", rf.ok}, {"args", {{"path", "src/calc.py"}}}});
        auto ef = tools.edit_file(exec_l1, {
            {"path", "src/calc.py"},
            {"old_text", "return a - b"},
            {"new_text", "return a + b"},
        });
        append_ev("execution", ef.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                  {{"tool", "edit_file"}, {"ok", ef.ok}, {"error", ef.error},
                   {"args", {{"path", "src/calc.py"}}}});

        auto ver_tok = StateMachine::begin_verifying(std::move(exec_l1));
        CommandRequest cmd_req{};
        cmd_req.command = approved_plan.acceptance_command;
        cmd_req.working_dir = local_cfg.workspace_root;
        cmd_req.timeout = std::chrono::milliseconds(local_cfg.command_policy.default_timeout_ms);
        cmd_req.max_output_bytes = local_cfg.command_policy.max_output_bytes;
        auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);

        append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L1,
                  {{"command", cmd_req.command},
                   {"exit_code", cmd_res.exit_code},
                   {"stdout", cmd_res.stdout_text},
                   {"stderr", cmd_res.stderr_text}});

        const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
        if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
            auto done = StateMachine::mark_completed(std::move(ver_tok));
            append_ev("execution", "run_finished", done.kind(), TierKind::L1, {{"exit_code", 0}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = done.kind();
            session_.diff_preview = diff;
            session_.busy = false;
            session_.status_message = "Completed cleanly on Tier L1 (exit_code=0).";
            refresh_telemetry_locked();
        } else {
            auto halted = StateMachine::halt(std::move(ver_tok));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L1,
                      {{"reason", "verification_failed"}, {"exit_code", cmd_res.exit_code}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.diff_preview = diff;
            session_.busy = false;
            session_.status_message = "Verification failed (exit_code=" + std::to_string(cmd_res.exit_code) + ").";
            refresh_telemetry_locked();
        }
        return;
    }

    // Real L1 execution loop via configured OpenAI-compatible endpoint
    OpenAiCompatClient real_client;
    CircuitBreaker cb(local_cfg.budgets);
    std::vector<ChatMessage> msgs{
        ChatMessage{"developer", std::string(kL1SystemPrompt), "", "", nlohmann::json::array()},
        ChatMessage{"user",
                    "[PHASE:EXECUTING:L1]\nExecute approved plan.md strictly within allowlist.\n\n" + plan_md,
                    "", "", nlohmann::json::array()},
    };

    while (!stop_requested_.load()) {
        auto st = cb.check();
        if (st.tripped) {
            auto halted = StateMachine::halt(std::move(exec_l1));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L1,
                      {{"reason", st.reason}, {"detail", st.detail}, {"exit_code", 1}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.diff_preview = capture_git_diff_preview(local_cfg.workspace_root);
            session_.busy = false;
            session_.status_message = st.detail;
            refresh_telemetry_locked();
            return;
        }

        LlmRequest req{};
        req.messages = msgs;
        req.tools = executing_tools_schema(TierKind::L1);
        const auto resp = real_client.chat_complete(local_cfg.l1, req);
        cb.record_iteration(resp.tokens_in, resp.tokens_out);
        append_ev("execution", "llm_turn", PhaseKind::ExecutingL1, TierKind::L1,
                  {{"tokens_in", resp.tokens_in},
                   {"tokens_out", resp.tokens_out},
                   {"latency_ms", resp.latency_ms},
                   {"tool_calls", resp.tool_calls.size()}});

        if (!resp.ok) {
            auto halted = StateMachine::halt(std::move(exec_l1));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L1,
                      {{"reason", "llm_error"}, {"detail", resp.error}, {"exit_code", 1}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.diff_preview = capture_git_diff_preview(local_cfg.workspace_root);
            session_.busy = false;
            session_.status_message = resp.error;
            refresh_telemetry_locked();
            return;
        }

        if (resp.tool_calls.empty()) {
            auto ver_tok = StateMachine::begin_verifying(std::move(exec_l1));
            CommandRequest cmd_req{};
            cmd_req.command = approved_plan.acceptance_command;
            cmd_req.working_dir = local_cfg.workspace_root;
            cmd_req.timeout = std::chrono::milliseconds(local_cfg.command_policy.default_timeout_ms);
            cmd_req.max_output_bytes = local_cfg.command_policy.max_output_bytes;
            auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);
            append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L1,
                      {{"command", cmd_req.command},
                       {"allowed", cmd_res.allowed},
                       {"exit_code", cmd_res.exit_code},
                       {"stdout", cmd_res.stdout_text},
                       {"stderr", cmd_res.stderr_text}});

            const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
            if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
                auto done = StateMachine::mark_completed(std::move(ver_tok));
                append_ev("execution", "run_finished", done.kind(), TierKind::L1,
                          {{"exit_code", 0}, {"summary", resp.content}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = done.kind();
                session_.diff_preview = diff;
                session_.busy = false;
                session_.status_message = "Completed cleanly on Tier L1 (exit_code=0).";
                refresh_telemetry_locked();
                return;
            }
            cb.record_verification_failure();
            exec_l1 = StateMachine::retry_after_verify_failure<TierL1>(std::move(ver_tok));
            msgs.push_back(ChatMessage{"assistant", resp.content, "", "", nlohmann::json::array()});
            msgs.push_back(ChatMessage{
                "user",
                "Acceptance command failed (exit_code=" + std::to_string(cmd_res.exit_code) +
                    "): " + cmd_res.stderr_text + "\nFix within allowlist or call escalate.",
                "", "", nlohmann::json::array()});
            continue;
        }

        nlohmann::json assistant_tcs = nlohmann::json::array();
        for (const auto& tc : resp.tool_calls) {
            assistant_tcs.push_back({
                {"id", tc.id},
                {"type", "function"},
                {"function", {{"name", tc.name}, {"arguments", tc.arguments.dump()}}},
            });
        }
        msgs.push_back(ChatMessage{"assistant", resp.content, "", "", std::move(assistant_tcs)});

        for (const auto& tc : resp.tool_calls) {
            if (tc.name == "read_file") {
                auto tr = tools.read_file(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "search_repo") {
                auto tr = tools.search_repo(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
            } else if (tc.name == "edit_file") {
                auto tr = tools.edit_file(exec_l1, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL1,
                          TierKind::L1,
                          {{"tool", "edit_file"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "edit_file", {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_executing(exec_l1, tc.arguments);
                if (tr.ok && tr.data.value("timed_out", false)) cb.record_command_timeout();
                else if (tr.ok) cb.reset_command_timeouts();
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL1,
                          TierKind::L1,
                          {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "escalate") {
                auto [tr, esc_tok] = tools.escalate(std::move(exec_l1), tc.arguments);
                append_ev("execution", "escalated", esc_tok.kind(), TierKind::L1, tr.to_json());
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = esc_tok.kind();
                if (tr.ok) {
                    session_.escalation = EscalationReport{
                        tr.data["observed_facts"].get<std::vector<std::string>>(),
                        tr.data["conflict_point"].get<std::string>(),
                        tr.data["blocker"].get<std::string>(),
                    };
                }
                session_.diff_preview = capture_git_diff_preview(local_cfg.workspace_root);
                session_.busy = false;
                session_.status_message = "L1 escalated conflict; awaiting L2 elevation.";
                refresh_telemetry_locked();
                return;
            } else {
                append_ev("execution", "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", tc.name}, {"reason", "Tool unavailable for Tier L1"}});
                msgs.push_back(ChatMessage{
                    "tool", ToolResult::failure("Tool unavailable in Tier L1").to_json().dump(),
                    tc.id, tc.name, {}});
            }
        }
    }
}

void ThermalHttpServer::run_l2_elevation(std::string run_id, bool mock_mode) {
    RunConfig local_cfg{};
    std::string proposal_md;
    std::optional<EscalationReport> escalation;
    ParsedPlan approved_plan{};
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        local_cfg = config_;
        proposal_md = session_.proposal_md;
        escalation = session_.escalation;
        if (session_.prefilter) approved_plan = session_.prefilter->parsed_plan;
    }

    auto append_ev = [&](const std::string& stream, const std::string& type, PhaseKind phase,
                         std::optional<TierKind> tier, nlohmann::json payload) {
        std::lock_guard<std::mutex> lock(state_mu_);
        ensure_log_locked();
        active_log_->append(stream, type, phase, tier, std::move(payload));
        refresh_telemetry_locked();
    };

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    tools.set_approved_allowlist(approved_plan.allowlist);
    PlanPreFilter prefilter(local_cfg.workspace_root);

    auto t0 = StateMachine::create_run(run_id);
    auto t1 = StateMachine::begin_planning(std::move(t0));
    auto t2 = StateMachine::submit_draft_plan(std::move(t1));
    auto t3 = StateMachine::pass_prefilter(std::move(t2));
    auto t4 = StateMachine::approve_intent_audit<TierL1>(std::move(t3));
    auto t5 = StateMachine::escalate_from_l1(std::move(t4));
    auto exec_l2 = StateMachine::elevate_to_l2(std::move(t5));

    if (mock_mode) {
        const std::string updated_plan =
            "## allowlist\n- src/calc.py\n- src/helper.py\n\n"
            "## cited_files_and_symbols\n- src/calc.py: add\n- src/helper.py: normalize\n\n"
            "## milestones_or_steps\n- Fix normalize() in src/helper.py\n- Fix add() in src/calc.py\n\n"
            "## acceptance_command\npython tests/test_calc.py\n";

        auto [upd_res, pf_tok] = tools.update_plan(std::move(exec_l2), {
            {"content", updated_plan},
            {"citations", nlohmann::json::array({"src/helper.py:normalize", "src/calc.py:add"})},
        });
        append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, TierKind::L2,
                  {{"tool", "update_plan"}, {"ok", upd_res.ok}});

        auto pf_res = prefilter.evaluate(updated_plan);
        if (!pf_res.passed) {
            append_ev("intent", "prefilter_rejected", PhaseKind::PreFilterCheck, TierKind::L2, pf_res.to_json());
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = PhaseKind::Halted;
            session_.prefilter = pf_res;
            session_.busy = false;
            refresh_telemetry_locked();
            return;
        }
        append_ev("intent", "prefilter_passed", PhaseKind::PreFilterCheck, TierKind::L2, pf_res.to_json());

        auto audit_tok = StateMachine::pass_prefilter(std::move(pf_tok));
        DeterministicIntentAuditor auditor;
        auto audit_res = auditor.audit(proposal_md, updated_plan, pf_res.parsed_plan);
        append_ev("intent", "intent_audit_approved", PhaseKind::IntentAudit, TierKind::L2, audit_res.to_json());

        auto exec_l2_again = StateMachine::approve_intent_audit<TierL2>(std::move(audit_tok));
        tools.set_approved_allowlist(pf_res.parsed_plan.allowlist);

        (void)tools.read_file({{"path", "src/helper.py"}});
        (void)tools.read_file({{"path", "src/calc.py"}});
        auto e1 = tools.edit_file(exec_l2_again, {
            {"path", "src/helper.py"}, {"old_text", "return x * 0"}, {"new_text", "return x"},
        });
        auto e2 = tools.edit_file(exec_l2_again, {
            {"path", "src/calc.py"},
            {"old_text", "return normalize(a) - normalize(b)"},
            {"new_text", "return normalize(a) + normalize(b)"},
        });
        append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                  {{"tool", "edit_file"}, {"ok", e1.ok}, {"args", {{"path", "src/helper.py"}}}});
        append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                  {{"tool", "edit_file"}, {"ok", e2.ok}, {"args", {{"path", "src/calc.py"}}}});

        auto ver_tok = StateMachine::begin_verifying(std::move(exec_l2_again));
        CommandRequest cmd_req{};
        cmd_req.command = pf_res.parsed_plan.acceptance_command;
        cmd_req.working_dir = local_cfg.workspace_root;
        cmd_req.timeout = std::chrono::milliseconds(local_cfg.command_policy.default_timeout_ms);
        cmd_req.max_output_bytes = local_cfg.command_policy.max_output_bytes;
        auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);

        append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L2,
                  {{"command", cmd_req.command},
                   {"exit_code", cmd_res.exit_code},
                   {"stdout", cmd_res.stdout_text},
                   {"stderr", cmd_res.stderr_text}});

        const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
        std::lock_guard<std::mutex> lock(state_mu_);
        session_.plan_md = updated_plan;
        session_.prefilter = pf_res;
        session_.intent_audit = audit_res;
        session_.diff_preview = diff;
        if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
            auto done = StateMachine::mark_completed(std::move(ver_tok));
            session_.phase = done.kind();
            active_log_->append("execution", "run_finished", done.kind(), TierKind::L2, {{"exit_code", 0}});
            session_.status_message = "Completed cleanly on Tier L2 (exit_code=0).";
        } else {
            auto halted = StateMachine::halt(std::move(ver_tok));
            session_.phase = halted.kind();
            active_log_->append("execution", "circuit_breaker_halt", halted.kind(), TierKind::L2,
                                {{"reason", "l2_verification_failed"}, {"exit_code", cmd_res.exit_code}});
            session_.status_message = "L2 verification failed.";
        }
        session_.busy = false;
        refresh_telemetry_locked();
        return;
    }

    // Real L2 execution loop
    OpenAiCompatClient real_client;
    LlmIntentAuditor llm_auditor(real_client, local_cfg.l2);
    CircuitBreaker cb(local_cfg.budgets);
    std::vector<ChatMessage> msgs{
        ChatMessage{"developer", std::string(kL2SystemPrompt), "", "", nlohmann::json::array()},
        ChatMessage{
            "user",
            "[PHASE:EXECUTING:L2]\nEscalation report: " +
                (escalation ? escalation->to_json().dump() : std::string("{}")) +
                "\nProposal:\n" + proposal_md +
                "\nDiagnose, call update_plan if needed, edit files within allowlist, and complete.",
            "", "", nlohmann::json::array()},
    };

    while (!stop_requested_.load()) {
        auto st = cb.check();
        if (st.tripped) {
            auto halted = StateMachine::halt(std::move(exec_l2));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L2,
                      {{"reason", st.reason}, {"detail", st.detail}, {"exit_code", 1}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.diff_preview = capture_git_diff_preview(local_cfg.workspace_root);
            session_.busy = false;
            session_.status_message = st.detail;
            refresh_telemetry_locked();
            return;
        }

        LlmRequest req{};
        req.messages = msgs;
        req.tools = executing_tools_schema(TierKind::L2);
        const auto resp = real_client.chat_complete(local_cfg.l2, req);
        cb.record_iteration(resp.tokens_in, resp.tokens_out);
        append_ev("execution", "llm_turn", PhaseKind::ExecutingL2, TierKind::L2,
                  {{"tokens_in", resp.tokens_in},
                   {"tokens_out", resp.tokens_out},
                   {"latency_ms", resp.latency_ms},
                   {"tool_calls", resp.tool_calls.size()}});

        if (!resp.ok) {
            auto halted = StateMachine::halt(std::move(exec_l2));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L2,
                      {{"reason", "llm_error"}, {"detail", resp.error}, {"exit_code", 1}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.busy = false;
            session_.status_message = resp.error;
            refresh_telemetry_locked();
            return;
        }

        if (resp.tool_calls.empty()) {
            auto ver_tok = StateMachine::begin_verifying(std::move(exec_l2));
            CommandRequest cmd_req{};
            cmd_req.command = approved_plan.acceptance_command;
            cmd_req.working_dir = local_cfg.workspace_root;
            cmd_req.timeout = std::chrono::milliseconds(local_cfg.command_policy.default_timeout_ms);
            cmd_req.max_output_bytes = local_cfg.command_policy.max_output_bytes;
            auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);
            append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L2,
                      {{"command", cmd_req.command},
                       {"exit_code", cmd_res.exit_code},
                       {"stdout", cmd_res.stdout_text},
                       {"stderr", cmd_res.stderr_text}});

            const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
            if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
                auto done = StateMachine::mark_completed(std::move(ver_tok));
                append_ev("execution", "run_finished", done.kind(), TierKind::L2,
                          {{"exit_code", 0}, {"summary", resp.content}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = done.kind();
                session_.diff_preview = diff;
                session_.busy = false;
                session_.status_message = "Completed cleanly on Tier L2 (exit_code=0).";
                refresh_telemetry_locked();
                return;
            }
            cb.record_verification_failure();
            exec_l2 = StateMachine::retry_after_verify_failure<TierL2>(std::move(ver_tok));
            msgs.push_back(ChatMessage{"assistant", resp.content, "", "", nlohmann::json::array()});
            msgs.push_back(ChatMessage{
                "user",
                "Acceptance command failed (exit_code=" + std::to_string(cmd_res.exit_code) + "). Fix and retry.",
                "", "", nlohmann::json::array()});
            continue;
        }

        nlohmann::json assistant_tcs = nlohmann::json::array();
        for (const auto& tc : resp.tool_calls) {
            assistant_tcs.push_back({
                {"id", tc.id},
                {"type", "function"},
                {"function", {{"name", tc.name}, {"arguments", tc.arguments.dump()}}},
            });
        }
        msgs.push_back(ChatMessage{"assistant", resp.content, "", "", std::move(assistant_tcs)});

        for (const auto& tc : resp.tool_calls) {
            if (tc.name == "read_file") {
                auto tr = tools.read_file(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                          {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "search_repo") {
                auto tr = tools.search_repo(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                          {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "search_repo", {}});
            } else if (tc.name == "edit_file") {
                auto tr = tools.edit_file(exec_l2, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL2,
                          TierKind::L2,
                          {{"tool", "edit_file"}, {"ok", tr.ok}, {"args", tc.arguments}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "edit_file", {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_executing(exec_l2, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL2,
                          TierKind::L2,
                          {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments}, {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "update_plan") {
                auto [tr, pf_tok] = tools.update_plan(std::move(exec_l2), tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, TierKind::L2,
                          {{"tool", "update_plan"}, {"ok", tr.ok}});
                const std::string updated_md = read_text(local_cfg.workspace_root / "plan.md");
                auto pf_res = prefilter.evaluate(updated_md);
                if (!pf_res.passed) {
                    append_ev("intent", "prefilter_rejected", PhaseKind::PreFilterCheck, TierKind::L2, pf_res.to_json());
                    auto halted = StateMachine::halt(std::move(pf_tok));
                    std::lock_guard<std::mutex> lock(state_mu_);
                    session_.phase = halted.kind();
                    session_.plan_md = updated_md;
                    session_.prefilter = pf_res;
                    session_.busy = false;
                    refresh_telemetry_locked();
                    return;
                }
                append_ev("intent", "prefilter_passed", PhaseKind::PreFilterCheck, TierKind::L2, pf_res.to_json());
                auto audit_tok = StateMachine::pass_prefilter(std::move(pf_tok));
                auto audit_res = llm_auditor.audit(proposal_md, updated_md, pf_res.parsed_plan);
                if (!audit_res.approved) {
                    append_ev("intent", "intent_audit_rejected", PhaseKind::IntentAudit, TierKind::L2, audit_res.to_json());
                    auto halted = StateMachine::halt(std::move(audit_tok));
                    std::lock_guard<std::mutex> lock(state_mu_);
                    session_.phase = halted.kind();
                    session_.plan_md = updated_md;
                    session_.prefilter = pf_res;
                    session_.intent_audit = audit_res;
                    session_.busy = false;
                    refresh_telemetry_locked();
                    return;
                }
                append_ev("intent", "intent_audit_approved", PhaseKind::IntentAudit, TierKind::L2, audit_res.to_json());
                approved_plan = pf_res.parsed_plan;
                tools.set_approved_allowlist(approved_plan.allowlist);
                {
                    std::lock_guard<std::mutex> lock(state_mu_);
                    session_.plan_md = updated_md;
                    session_.prefilter = pf_res;
                    session_.intent_audit = audit_res;
                }
                exec_l2 = StateMachine::approve_intent_audit<TierL2>(std::move(audit_tok));
                msgs.push_back(ChatMessage{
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

nlohmann::json ThermalHttpServer::handle_push_proposal(const nlohmann::json& body) {
    const std::string content = body.value("content", std::string{});
    const bool async = body.value("async", false);
    const std::string explicit_plan = body.value("plan_md", std::string{});
    if (content.empty()) {
        return nlohmann::json{{"ok", false}, {"error", "proposal 'content' must be non-empty"}};
    }

    std::string run_id;
    bool conflict_demo = false;
    bool mock_mode = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.busy) {
            return nlohmann::json{{"ok", false}, {"error", "A run step is already in progress"}};
        }
        const auto saved_chat = session_.intent_messages;
        session_ = BridgeSessionState{};
        session_.intent_messages = saved_chat;
        session_.run_id = body.value("run_id", make_session_run_id());
        session_.proposal_md = content;
        session_.tier = config_.planner_tier;
        session_.conflict_demo = body.value("conflict_demo", false);
        session_.mock_mode = body.contains("mock_mode") && body["mock_mode"].is_boolean()
            ? body["mock_mode"].get<bool>()
            : config_.mock_mode;
        session_.phase = PhaseKind::Planning;
        session_.busy = true;
        session_.status_message = "Starting Planning phase...";

        ensure_log_locked();
        seed_demo_workspace_if_needed_locked();
        refresh_workspace_info_locked();

        GitSnapshotManager git_mgr(config_.workspace_root);
        if (config_.enable_git_snapshot && git_mgr.is_git_repo()) {
            session_.git_baseline = git_mgr.capture_baseline();
        }

        active_log_->append("intent", "proposal_pushed", PhaseKind::Planning, session_.tier,
                            {{"bytes", content.size()},
                             {"conflict_demo", session_.conflict_demo},
                             {"mock_mode", session_.mock_mode}});
        refresh_telemetry_locked();

        run_id = session_.run_id;
        conflict_demo = session_.conflict_demo;
        mock_mode = session_.mock_mode;
    }

    launch_or_run(async, [this, run_id, content, explicit_plan, conflict_demo, mock_mode]() {
        run_planning_and_verification(run_id, content, explicit_plan, conflict_demo, mock_mode);
    });

    std::lock_guard<std::mutex> lock(state_mu_);
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_verify_plan(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (session_.busy) {
        return nlohmann::json{{"ok", false}, {"error", "A run step is already in progress"}};
    }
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
    const bool async = body.value("async", false);
    std::string run_id;
    bool conflict_demo = false;
    bool mock_mode = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.busy) {
            return nlohmann::json{{"ok", false}, {"error", "A run step is already in progress"}};
        }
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
        session_.busy = true;
        session_.status_message = "Executing approved plan on Tier L1...";
        active_log_->append("intent", "plan_approved", PhaseKind::ExecutingL1, TierKind::L1,
                            {{"allowlist", session_.prefilter->parsed_plan.allowlist}});
        refresh_telemetry_locked();

        run_id = session_.run_id;
        conflict_demo = session_.conflict_demo;
        mock_mode = session_.mock_mode;
    }

    launch_or_run(async, [this, run_id, conflict_demo, mock_mode]() {
        run_l1_execution(run_id, conflict_demo, mock_mode);
    });

    std::lock_guard<std::mutex> lock(state_mu_);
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
    const bool async = body.value("async", false);
    std::string run_id;
    bool mock_mode = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.busy) {
            return nlohmann::json{{"ok", false}, {"error", "A run step is already in progress"}};
        }
        ensure_log_locked();
        session_.phase = PhaseKind::ExecutingL2;
        session_.tier = TierKind::L2;
        session_.busy = true;
        session_.status_message = "Elevating to Tier L2...";
        active_log_->append("execution", "elevated_to_l2", PhaseKind::ExecutingL2, TierKind::L2,
                            {{"from_phase", "Escalated"}});
        refresh_telemetry_locked();
        run_id = session_.run_id;
        mock_mode = session_.mock_mode;
    }

    launch_or_run(async, [this, run_id, mock_mode]() {
        run_l2_elevation(run_id, mock_mode);
    });

    std::lock_guard<std::mutex> lock(state_mu_);
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_rollback(const nlohmann::json& body) {
    (void)body;
    std::lock_guard<std::mutex> lock(state_mu_);
    if (session_.busy) {
        return nlohmann::json{{"ok", false}, {"error", "Cannot rollback while execution is running"}};
    }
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
    session_.diff_preview.clear();
    session_.phase = PhaseKind::Halted;
    active_log_->append("execution", "git_rollback", PhaseKind::Halted, session_.tier,
                        {{"ok", rb.ok},
                         {"diff_artifact", rb.diff_artifact_path},
                         {"error", rb.error}});
    refresh_telemetry_locked();
    refresh_workspace_info_locked();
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
            {"version", "0.1.1"},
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

    server_.Get("/api/config", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_get_config().dump(), "application/json");
    });

    auto bind_post = [this](const std::string& path, auto handler) {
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

    bind_post("/api/config", [this](const nlohmann::json& b) { return handle_post_config(b); });
    // /api/config/test always returns HTTP 200 with structured { ok, http_status, error, ... }
    server_.Post("/api/config/test", [this](const httplib::Request& req, httplib::Response& res) {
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
        res.status = 200;
        res.set_content(handle_test_config(body).dump(), "application/json");
    });

    bind_post("/api/workspace", [this](const nlohmann::json& b) { return handle_post_workspace(b); });
    bind_post("/api/workspace/browse", [this](const nlohmann::json& b) { return handle_browse_workspace(b); });
    bind_post("/api/intent/chat", [this](const nlohmann::json& b) { return handle_intent_chat(b); });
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

int ThermalHttpServer::serve_blocking_range(
    int start_port,
    int end_port,
    std::function<void(int)> on_bound) {
    stop_requested_.store(false);
    int bound = -1;
    for (int p = start_port; p <= end_port; ++p) {
        if (server_.bind_to_port("127.0.0.1", p)) {
            bound = p;
            break;
        }
    }
    if (bound <= 0) {
        return -1;
    }
    bound_port_.store(bound);
    running_.store(true);
    if (on_bound) {
        on_bound(bound);
    }
    server_.listen_after_bind();
    running_.store(false);
    return bound;
}

void ThermalHttpServer::stop() {
    stop_requested_.store(true);
    server_.stop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    join_worker_if_finished();
    running_.store(false);
}

}  // namespace thermal
