#include "thermal/http_server.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <set>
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

bool is_safe_session_id(const std::string& id) {
    if (id.empty() || id.size() > 80) return false;
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

PhaseKind parse_phase_kind(const std::string& name) {
    if (name == "Planning") return PhaseKind::Planning;
    if (name == "PreFilterCheck") return PhaseKind::PreFilterCheck;
    if (name == "IntentAudit") return PhaseKind::IntentAudit;
    if (name == "ExecutingL1") return PhaseKind::ExecutingL1;
    if (name == "ExecutingL2") return PhaseKind::ExecutingL2;
    if (name == "Verifying") return PhaseKind::Verifying;
    if (name == "Completed") return PhaseKind::Completed;
    if (name == "Escalated") return PhaseKind::Escalated;
    if (name == "Halted") return PhaseKind::Halted;
    return PhaseKind::Idle;
}

std::string derive_title_from_text(const std::string& text) {
    std::string out;
    for (char c : text) {
        if (c == '\n' || c == '\r') break;
        if (c == '#' || c == '`' || c == '*') continue;
        out.push_back(c);
        if (out.size() >= 48) break;
    }
    while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return out.empty() ? std::string{"New Session"} : out;
}

void apply_local_cors(const httplib::Request& req, httplib::Response& res) {
    const std::string origin = req.get_header_value("Origin");
    if (origin.rfind("http://127.0.0.1", 0) == 0 ||
        origin.rfind("http://localhost", 0) == 0 ||
        origin == "https://dwwlsm.github.io") {
        res.set_header("Access-Control-Allow-Origin", origin);
        res.set_header("Vary", "Origin");
    } else {
        res.set_header("Access-Control-Allow-Origin", "http://127.0.0.1:5173");
    }
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
    if (req.get_header_value("Access-Control-Request-Private-Network") == "true" ||
        origin == "https://dwwlsm.github.io") {
        res.set_header("Access-Control-Allow-Private-Network", "true");
    }
}

nlohmann::json planning_tools_schema() {
    return nlohmann::json::array({
        {{"type", "function"},
         {"function",
          {{"name", "read_file"},
           {"description", "Read a file inside workspace (optionally with start_line/end_line) and record its SHA-256 hash."},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"path", {{"type", "string"}}},
               {"start_line", {{"type", "integer"}}},
               {"end_line", {{"type", "integer"}}}}},
             {"required", nlohmann::json::array({"path"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "list_dir"},
           {"description", "List files and subdirectories inside workspace."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}}}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "glob"},
           {"description", "Find files matching a glob pattern (e.g. '**/*.cpp', 'src/*.ts')."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"pattern", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"pattern"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "search_repo"},
           {"description", "Search text inside workspace files (grep)."},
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
             {"properties", {{"command", {{"type", "string"}}}, {"cwd", {{"type", "string"}}}}},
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
           {"description", "Read a file inside workspace (required before edit_file). Supports optional start_line/end_line."},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"path", {{"type", "string"}}},
               {"start_line", {{"type", "integer"}}},
               {"end_line", {{"type", "integer"}}}}},
             {"required", nlohmann::json::array({"path"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "list_dir"},
           {"description", "List directory entries inside workspace."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}}}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "glob"},
           {"description", "Find files matching a glob pattern inside workspace."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"pattern", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"pattern"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "search_repo"},
           {"description", "Search text inside workspace files (grep)."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"query", {{"type", "string"}}}, {"path", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"query"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "edit_file"},
           {"description", "Edit an allowlisted file after reading it (old_text+new_text or full content). Returns unified diff."},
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
          {{"name", "write_file"},
           {"description", "Create or overwrite an allowlisted file after observing it with read_file."},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"path", {{"type", "string"}}},
               {"content", {{"type", "string"}}}}},
             {"required", nlohmann::json::array({"path", "content"})}}}}}},
        {{"type", "function"},
         {"function",
          {{"name", "run_cmd"},
           {"description", "Run an allowlisted command inside workspace (captures stdout, stderr, exit_code)."},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"command", {{"type", "string"}}},
               {"cwd", {{"type", "string"}}},
               {"timeout_ms", {{"type", "integer"}}}}},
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

nlohmann::json compact_tool_data_for_log(const std::string& tool_name, const nlohmann::json& data) {
    if (!data.is_object()) return data;
    if (tool_name == "read_file") {
        std::string content = data.value("content", std::string{});
        std::string preview = content.size() > 1600 ? (content.substr(0, 1600) + "\n... [truncated]") : content;
        return nlohmann::json{
            {"path", data.value("path", std::string{})},
            {"exists", data.value("exists", false)},
            {"bytes", data.value("bytes", std::size_t{0})},
            {"total_lines", data.value("total_lines", std::size_t{0})},
            {"start_line", data.value("start_line", 1)},
            {"end_line", data.value("end_line", 0)},
            {"preview", preview},
        };
    }
    return data;
}

bool is_binary_content(const std::string& data) {
    const std::size_t check_len = std::min<std::size_t>(data.size(), 4096);
    for (std::size_t i = 0; i < check_len; ++i) {
        if (data[i] == '\0') return true;
    }
    return false;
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
    nlohmann::json j{
        {"role", role},
        {"content", content},
        {"ts", ts},
    };
    if (!reasoning.empty()) {
        j["reasoning"] = reasoning;
    }
    return j;
}

nlohmann::json SessionSummary::to_json() const {
    return nlohmann::json{
        {"id", id},
        {"title", title},
        {"workspace_path", workspace_path},
        {"updated_at", updated_at},
        {"phase", phase},
        {"tier", tier},
        {"message_count", message_count},
        {"event_count", event_count},
    };
}

nlohmann::json BridgeSessionState::to_json() const {
    nlohmann::json msgs = nlohmann::json::array();
    for (const auto& m : intent_messages) {
        msgs.push_back(m.to_json());
    }
    nlohmann::json j{
        {"run_id", run_id},
        {"title", title},
        {"phase", std::string(to_string(phase))},
        {"tier", std::string(to_string(tier))},
        {"busy", busy},
        {"status_message", status_message},
        {"proposal_md", proposal_md},
        {"plan_md", plan_md},
        {"active_runtime", active_runtime.empty() ? std::string{"none"} : active_runtime},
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
    if (delivery_report.has_value()) {
        j["delivery_report"] = delivery_report->to_json();
    }
    return j;
}

ThermalHttpServer::ThermalHttpServer(
    RunConfig config,
    std::filesystem::path static_shell_dir,
    std::filesystem::path user_config_path)
    : config_(std::move(config)),
      user_config_path_(std::move(user_config_path)),
      static_shell_dir_(std::move(static_shell_dir)),
      vault_(
          user_config_path_.has_parent_path() ? user_config_path_.parent_path() : SecretVault::default_vault_dir(),
          user_config_path_ == UserSettings::default_config_path() &&
              std::getenv("THERMAL_CONFIG_DIR") == nullptr &&
              std::getenv("THERMAL_VAULT_DIR") == nullptr) {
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
        settings_.intent = config_.l2;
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

std::filesystem::path ThermalHttpServer::runs_root_locked() const {
    return config_.runs_dir.is_absolute()
        ? config_.runs_dir
        : (config_.workspace_root / config_.runs_dir);
}

void ThermalHttpServer::push_stream_delta(
    const std::string& run_id,
    const std::string& type,
    nlohmann::json payload) {
    std::lock_guard<std::mutex> lock(stream_mu_);
    stream_ring_.push_back(EphemeralStreamFrame{
        next_stream_id_++,
        run_id,
        type,
        std::move(payload),
    });
    while (stream_ring_.size() > 512) {
        stream_ring_.pop_front();
    }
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
        if (name == ".git" || name == "node_modules" || name == "build" || name == "build-release" || name == "runs") {
            continue;
        }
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
    req.max_output_bytes = 65536;
    const auto res = runner.run(req, {"git"});
    return res.allowed ? res.stdout_text : std::string{};
}

std::vector<std::string> ThermalHttpServer::capture_git_status_lines(const std::filesystem::path& dir) const {
    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    CommandRequest req{};
    req.command = "git status --porcelain";
    req.working_dir = dir;
    req.timeout = std::chrono::milliseconds(5000);
    req.max_output_bytes = 16384;
    const auto res = runner.run(req, {"git"});
    std::vector<std::string> lines;
    if (!res.allowed) return lines;
    std::istringstream iss(res.stdout_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(std::move(line));
    }
    return lines;
}

void ThermalHttpServer::refresh_workspace_info_locked() {
    session_.workspace = inspect_workspace(config_.workspace_root);
}

void ThermalHttpServer::ensure_log_locked() {
    const bool is_new = session_.run_id.empty();
    if (is_new) {
        session_.run_id = make_session_run_id();
    }
    const auto runs_root = runs_root_locked();
    std::error_code ec;
    std::filesystem::create_directories(runs_root, ec);
    session_.jsonl_log_path = runs_root / (session_.run_id + ".jsonl");
    const bool file_existed = std::filesystem::exists(session_.jsonl_log_path, ec);
    if (!active_log_ || active_log_->run_id() != session_.run_id) {
        active_log_ = std::make_unique<JsonlEventLog>(session_.jsonl_log_path, session_.run_id);
        sync_log_redactor_locked();
        if (!file_existed) {
            active_log_->append("intent", "session_meta", session_.phase, session_.tier,
                                {{"title", session_.title},
                                 {"workspace_path", config_.workspace_root.generic_string()}});
        }
    }
}

void ThermalHttpServer::sync_log_redactor_locked() {
    if (active_log_) {
        active_log_->set_redactor(
            std::make_shared<SecretRedactor>(vault_.all_secret_pairs_for_redaction()));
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

std::vector<SessionSummary> ThermalHttpServer::list_sessions_locked() const {
    std::vector<SessionSummary> out;
    const auto runs_root = runs_root_locked();
    std::error_code ec;
    if (!std::filesystem::exists(runs_root, ec)) {
        return out;
    }

    for (const auto& entry : std::filesystem::directory_iterator(runs_root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".jsonl") continue;
        const std::string id = entry.path().stem().string();
        if (!is_safe_session_id(id)) continue;

        const auto events = JsonlEventLog::read_all(entry.path());
        SessionSummary sum{};
        sum.id = id;
        sum.title = id;
        sum.workspace_path = config_.workspace_root.generic_string();
        sum.event_count = events.size();

        for (const auto& ev : events) {
            sum.updated_at = ev.ts;
            if (!ev.phase.empty()) sum.phase = ev.phase;
            if (!ev.tier.empty()) sum.tier = ev.tier;
            if (ev.type == "session_meta") {
                if (ev.payload.contains("title") && ev.payload["title"].is_string() &&
                    !ev.payload["title"].get<std::string>().empty()) {
                    sum.title = ev.payload["title"].get<std::string>();
                }
                if (ev.payload.contains("workspace_path") && ev.payload["workspace_path"].is_string()) {
                    sum.workspace_path = ev.payload["workspace_path"].get<std::string>();
                }
            } else if (ev.type == "intent_chat_turn") {
                sum.message_count += 2;
                if (sum.title == id || sum.title == "New Session") {
                    if (ev.payload.contains("user_message") && ev.payload["user_message"].is_string()) {
                        sum.title = derive_title_from_text(ev.payload["user_message"].get<std::string>());
                    }
                }
            } else if (ev.type == "proposal_pushed") {
                if ((sum.title == id || sum.title == "New Session") &&
                    ev.payload.contains("content") && ev.payload["content"].is_string()) {
                    sum.title = derive_title_from_text(ev.payload["content"].get<std::string>());
                }
            }
        }
        out.push_back(std::move(sum));
    }

    std::sort(out.begin(), out.end(), [](const SessionSummary& a, const SessionSummary& b) {
        if (a.updated_at != b.updated_at) return a.updated_at > b.updated_at;
        return a.id > b.id;
    });
    return out;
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
        const std::string provider_id = body.is_object() ? body.value("provider_id", std::string{}) : std::string{};
        const std::string tier_sel = body.is_object() ? body.value("tier", std::string{"l2"}) : "l2";
        bool matched_provider = false;
        if (!provider_id.empty()) {
            for (const auto& p : draft.providers) {
                if (p.id == provider_id) {
                    target.base_url = p.base_url;
                    target.api_key = p.api_key;
                    target.api_key_env = p.api_key_env;
                    target.compat = p.compat;
                    target.model = body.value("model", p.models.empty() ? std::string{"gpt-4o-mini"} : p.models.front());
                    target.timeout_ms = 15000;
                    matched_provider = true;
                    break;
                }
            }
        }
        if (!matched_provider) {
            if (tier_sel == "l1" || tier_sel == "L1") target = draft.resolve_l1_endpoint();
            else if (tier_sel == "intent") target = draft.resolve_intent_endpoint();
            else target = draft.resolve_l2_endpoint();
            if (body.is_object() && body.contains("model") && body["model"].is_string() &&
                !body["model"].get<std::string>().empty()) {
                target.model = body["model"].get<std::string>();
            }
            target.timeout_ms = std::min(target.timeout_ms, 15000);
        }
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

nlohmann::json ThermalHttpServer::handle_get_sandbox() {
    std::lock_guard<std::mutex> lock(state_mu_);
    const auto caps = probe_os_sandbox_capabilities();
    return nlohmann::json{
        {"ok", true},
        {"capabilities", caps.to_json()},
        {"mode", std::string(to_string(settings_.permissions.execution_mode))},
        {"strict_mode", settings_.permissions.strict_mode},
        {"allow_network", settings_.permissions.allow_network},
    };
}

nlohmann::json ThermalHttpServer::handle_list_secrets() {
    const auto list = vault_.list_metadata();
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& s : list) {
        arr.push_back(s.to_json());
    }
    return nlohmann::json{
        {"ok", true},
        {"backend", vault_.storage_backend_name()},
        {"secrets", std::move(arr)},
    };
}

nlohmann::json ThermalHttpServer::handle_set_secret(const nlohmann::json& body) {
    if (!body.is_object()) {
        return nlohmann::json{{"ok", false}, {"error", "Payload must be a JSON object"}};
    }
    const std::string name = body.value("name", std::string{});
    const std::string value = body.value("value", std::string{});
    const bool enabled = body.value("enabled", true);
    std::string err;
    if (!vault_.set_secret(name, value, enabled, &err)) {
        return nlohmann::json{{"ok", false}, {"error", err}};
    }
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        sync_log_redactor_locked();
    }
    return handle_list_secrets();
}

nlohmann::json ThermalHttpServer::handle_toggle_secret(const nlohmann::json& body) {
    if (!body.is_object() || !body.contains("name") || !body["name"].is_string() ||
        !body.contains("enabled") || !body["enabled"].is_boolean()) {
        return nlohmann::json{{"ok", false}, {"error", "Required fields: string 'name' and boolean 'enabled'"}};
    }
    std::string err;
    if (!vault_.set_enabled(body["name"].get<std::string>(), body["enabled"].get<bool>(), &err)) {
        return nlohmann::json{{"ok", false}, {"error", err}};
    }
    return handle_list_secrets();
}

nlohmann::json ThermalHttpServer::handle_delete_secret(const nlohmann::json& body) {
    if (!body.is_object() || !body.contains("name") || !body["name"].is_string()) {
        return nlohmann::json{{"ok", false}, {"error", "Required field: string 'name'"}};
    }
    std::string err;
    if (!vault_.remove_secret(body["name"].get<std::string>(), &err)) {
        return nlohmann::json{{"ok", false}, {"error", err}};
    }
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        sync_log_redactor_locked();
    }
    return handle_list_secrets();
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

nlohmann::json ThermalHttpServer::handle_workspace_tree(const std::string& rel_path) {
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(ws_root, CommandPolicyConfig{}, runner);
    auto tr = tools.list_dir(nlohmann::json{{"path", rel_path}});
    if (!tr.ok) {
        return nlohmann::json{{"ok", false}, {"error", tr.error}};
    }

    // Annotate entries with git modified flags if workspace is a git repo
    std::set<std::string> modified_paths;
    for (const auto& line : capture_git_status_lines(ws_root)) {
        if (line.size() > 3) {
            std::string p = line.substr(3);
            std::replace(p.begin(), p.end(), '\\', '/');
            modified_paths.insert(p);
        }
    }

    if (tr.data.contains("entries") && tr.data["entries"].is_array()) {
        for (auto& e : tr.data["entries"]) {
            const std::string p = e.value("path", std::string{});
            bool mod = modified_paths.count(p) > 0;
            if (!mod && e.value("type", std::string{}) == "dir") {
                const std::string prefix = p + "/";
                for (const auto& mp : modified_paths) {
                    if (mp.rfind(prefix, 0) == 0) {
                        mod = true;
                        break;
                    }
                }
            }
            e["modified"] = mod;
        }
    }

    return nlohmann::json{
        {"ok", true},
        {"path", tr.data.value("path", std::string{"."})},
        {"entries", tr.data["entries"]},
    };
}

nlohmann::json ThermalHttpServer::handle_workspace_file(const std::string& rel_path) {
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }
    if (rel_path.empty()) {
        return nlohmann::json{{"ok", false}, {"error", "Query parameter 'path' is required"}};
    }

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    AtomicToolRuntime tools(ws_root, CommandPolicyConfig{}, runner);
    std::filesystem::path abs_path;
    auto norm = tools.normalize_workspace_path(rel_path, &abs_path);
    if (!norm) {
        return nlohmann::json{{"ok", false}, {"error", "Path escapes workspace root"}};
    }
    std::error_code ec;
    if (!std::filesystem::exists(abs_path, ec) || !std::filesystem::is_regular_file(abs_path, ec)) {
        return nlohmann::json{{"ok", false}, {"error", "File not found: " + *norm}};
    }

    const auto file_size = std::filesystem::file_size(abs_path, ec);
    constexpr std::uint64_t kMaxViewBytes = 512 * 1024;
    std::ifstream in(abs_path, std::ios::binary);
    if (!in.is_open()) {
        return nlohmann::json{{"ok", false}, {"error", "Unable to open file"}};
    }

    std::string content;
    bool truncated = false;
    if (file_size > kMaxViewBytes) {
        content.resize(static_cast<std::size_t>(kMaxViewBytes));
        in.read(content.data(), static_cast<std::streamsize>(kMaxViewBytes));
        truncated = true;
    } else {
        std::ostringstream oss;
        oss << in.rdbuf();
        content = oss.str();
    }

    if (is_binary_content(content)) {
        return nlohmann::json{
            {"ok", true},
            {"path", *norm},
            {"bytes", file_size},
            {"binary", true},
            {"truncated", false},
            {"content", ""},
        };
    }

    return nlohmann::json{
        {"ok", true},
        {"path", *norm},
        {"bytes", file_size},
        {"binary", false},
        {"truncated", truncated},
        {"content", std::move(content)},
    };
}

nlohmann::json ThermalHttpServer::handle_workspace_git() {
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }
    const auto info = inspect_workspace(ws_root);
    const auto status_lines = info.is_git_repo ? capture_git_status_lines(ws_root) : std::vector<std::string>{};
    const auto diff = info.is_git_repo ? capture_git_diff_preview(ws_root) : std::string{};
    return nlohmann::json{
        {"ok", true},
        {"workspace", info.to_json()},
        {"status_lines", status_lines},
        {"diff", diff},
    };
}

nlohmann::json ThermalHttpServer::handle_save_docs(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!body.is_object()) {
        return nlohmann::json{{"ok", false}, {"error", "Invalid JSON payload"}};
    }
    const std::string doc = body.value("doc", std::string{});
    if (!body.contains("content") || !body["content"].is_string()) {
        return nlohmann::json{{"ok", false}, {"error", "String 'content' is required"}};
    }
    const std::string content = body["content"].get<std::string>();
    if (doc == "proposal") {
        session_.proposal_md = content;
        write_text(config_.workspace_root / "proposal.md", content);
    } else if (doc == "plan") {
        session_.plan_md = content;
        write_text(config_.workspace_root / "plan.md", content);
    } else {
        return nlohmann::json{{"ok", false}, {"error", "doc must be 'proposal' or 'plan'"}};
    }
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

nlohmann::json ThermalHttpServer::handle_list_templates() {
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }
    IntentTemplateStore store(ws_root);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& t : store.list_all()) {
        arr.push_back(t.to_json());
    }
    return nlohmann::json{
        {"ok", true},
        {"templates_dir", store.templates_dir().generic_string()},
        {"templates", std::move(arr)},
    };
}

nlohmann::json ThermalHttpServer::handle_save_template(const nlohmann::json& body) {
    if (!body.is_object()) {
        return nlohmann::json{{"ok", false}, {"error", "Template payload must be a JSON object"}};
    }
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }
    IntentTemplateStore store(ws_root);
    IntentTemplate tmpl{};
    if (body.contains("markdown") && body["markdown"].is_string()) {
        auto parsed = IntentTemplateStore::parse_markdown(
            body["markdown"].get<std::string>(),
            body.value("slug", std::string{}));
        if (!parsed) {
            return nlohmann::json{{"ok", false}, {"error", "Unable to parse template markdown"}};
        }
        tmpl = std::move(*parsed);
    } else {
        tmpl.slug = body.value("slug", std::string{});
        tmpl.title = body.value("title", std::string{});
        tmpl.description = body.value("description", std::string{});
        tmpl.track = body.value("track", std::string{"general"});
        tmpl.runtime = body.value("runtime", std::string{"none"});
        tmpl.body = body.value("body", std::string{});
        if (body.contains("params") && body["params"].is_array()) {
            for (const auto& p : body["params"]) {
                if (!p.is_object()) continue;
                tmpl.params.push_back(IntentTemplateParam{
                    p.value("name", std::string{}),
                    p.value("label", std::string{}),
                    p.value("default_value", std::string{}),
                    p.value("description", std::string{}),
                });
            }
        }
    }

    IntentTemplate saved{};
    std::string err;
    if (!store.save(std::move(tmpl), &saved, &err)) {
        return nlohmann::json{{"ok", false}, {"error", err}};
    }

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ensure_log_locked();
        active_log_->append("intent", "template_saved", session_.phase, session_.tier,
                            {{"slug", saved.slug}, {"title", saved.title}, {"track", saved.track}});
        refresh_telemetry_locked();
    }

    auto list_reply = handle_list_templates();
    list_reply["template"] = saved.to_json();
    return list_reply;
}

nlohmann::json ThermalHttpServer::handle_delete_template(const nlohmann::json& body) {
    if (!body.is_object() || !body.contains("slug") || !body["slug"].is_string()) {
        return nlohmann::json{{"ok", false}, {"error", "String 'slug' is required"}};
    }
    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ws_root = config_.workspace_root;
    }
    IntentTemplateStore store(ws_root);
    std::string err;
    if (!store.remove(body["slug"].get<std::string>(), &err)) {
        return nlohmann::json{{"ok", false}, {"error", err}};
    }
    return handle_list_templates();
}

nlohmann::json ThermalHttpServer::handle_instantiate_template(const nlohmann::json& body) {
    if (!body.is_object() || !body.contains("slug") || !body["slug"].is_string()) {
        return nlohmann::json{{"ok", false}, {"error", "String 'slug' is required"}};
    }
    const std::string slug = body["slug"].get<std::string>();
    const nlohmann::json values = body.contains("values") ? body["values"] : nlohmann::json::object();

    std::filesystem::path ws_root;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.busy) {
            return nlohmann::json{{"ok", false}, {"error", "A run is currently in progress"}};
        }
        ws_root = config_.workspace_root;
    }

    IntentTemplateStore store(ws_root);
    auto tmpl = store.get(slug);
    if (!tmpl) {
        return nlohmann::json{{"ok", false}, {"error", "Template not found: " + slug}};
    }

    const std::string rendered = IntentTemplateStore::render_body(*tmpl, values);
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ensure_log_locked();
        session_.proposal_md = rendered;
        session_.active_runtime = tmpl->runtime.empty() ? std::string{"none"} : tmpl->runtime;
        write_text(config_.workspace_root / "proposal.md", rendered);
        if (session_.title == "New Session" || session_.title == session_.run_id) {
            session_.title = derive_title_from_text(rendered);
        }
        session_.status_message = "Proposal instantiated from template '" + tmpl->title + "'";
        active_log_->append("intent", "template_instantiated", session_.phase, session_.tier,
                            {{"slug", tmpl->slug},
                             {"title", tmpl->title},
                             {"runtime", session_.active_runtime},
                             {"values", values},
                             {"proposal_md", rendered}});
        refresh_telemetry_locked();
        return nlohmann::json{
            {"ok", true},
            {"slug", tmpl->slug},
            {"proposal_md", rendered},
            {"state", session_.to_json()},
        };
    }
}

nlohmann::json ThermalHttpServer::handle_list_sessions() {
    std::lock_guard<std::mutex> lock(state_mu_);
    auto list = list_sessions_locked();
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& s : list) {
        arr.push_back(s.to_json());
    }
    return nlohmann::json{
        {"ok", true},
        {"active_session_id", session_.run_id},
        {"sessions", std::move(arr)},
    };
}

nlohmann::json ThermalHttpServer::handle_new_session(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (session_.busy) {
        return nlohmann::json{{"ok", false}, {"error", "Stop the active run before starting a new session"}};
    }
    session_ = BridgeSessionState{};
    session_.run_id = make_session_run_id();
    session_.title = body.is_object() ? body.value("title", std::string{"New Session"}) : "New Session";
    session_.tier = config_.planner_tier;
    session_.mock_mode = config_.mock_mode;
    active_log_.reset();
    ensure_log_locked();
    refresh_workspace_info_locked();
    refresh_telemetry_locked();

    return nlohmann::json{
        {"ok", true},
        {"state", session_.to_json()},
    };
}

nlohmann::json ThermalHttpServer::handle_load_session(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (session_.busy) {
        return nlohmann::json{{"ok", false}, {"error", "Stop the active run before switching sessions"}};
    }
    const std::string id = body.value("session_id", std::string{});
    if (!is_safe_session_id(id)) {
        return nlohmann::json{{"ok", false}, {"error", "Invalid session_id"}};
    }

    const auto log_path = runs_root_locked() / (id + ".jsonl");
    if (!std::filesystem::exists(log_path)) {
        return nlohmann::json{{"ok", false}, {"error", "Session log not found: " + id}};
    }

    const auto events = JsonlEventLog::read_all(log_path);
    BridgeSessionState restored{};
    restored.run_id = id;
    restored.title = id;
    restored.jsonl_log_path = log_path;
    restored.tier = config_.planner_tier;
    restored.mock_mode = config_.mock_mode;

    for (const auto& ev : events) {
        if (!ev.phase.empty()) restored.phase = parse_phase_kind(ev.phase);
        if (ev.tier == "L1") restored.tier = TierKind::L1;
        else if (ev.tier == "L2") restored.tier = TierKind::L2;

        if (ev.type == "session_meta") {
            if (ev.payload.contains("title") && ev.payload["title"].is_string()) {
                restored.title = ev.payload["title"].get<std::string>();
            }
        } else if (ev.type == "intent_chat_turn") {
            if (ev.payload.contains("user_message") && ev.payload["user_message"].is_string()) {
                restored.intent_messages.push_back(IntentChatMessage{
                    "user", ev.payload["user_message"].get<std::string>(), "", ev.ts});
            }
            if (ev.payload.contains("assistant_reply") && ev.payload["assistant_reply"].is_string()) {
                restored.intent_messages.push_back(IntentChatMessage{
                    "assistant",
                    ev.payload["assistant_reply"].get<std::string>(),
                    ev.payload.value("reasoning", std::string{}),
                    ev.ts});
            }
            if (ev.payload.contains("proposal_md") && ev.payload["proposal_md"].is_string() &&
                !ev.payload["proposal_md"].get<std::string>().empty()) {
                restored.proposal_md = ev.payload["proposal_md"].get<std::string>();
            }
        } else if (ev.type == "proposal_pushed") {
            if (ev.payload.contains("content") && ev.payload["content"].is_string()) {
                restored.proposal_md = ev.payload["content"].get<std::string>();
            }
        } else if (ev.type == "tool_call" &&
                   (ev.payload.value("tool", std::string{}) == "draft_plan" ||
                    ev.payload.value("tool", std::string{}) == "update_plan")) {
            if (ev.payload.contains("plan_md") && ev.payload["plan_md"].is_string()) {
                restored.plan_md = ev.payload["plan_md"].get<std::string>();
            }
        } else if (ev.type == "prefilter_passed" || ev.type == "prefilter_rejected") {
            PreFilterResult pf{};
            pf.passed = ev.payload.value("passed", ev.type == "prefilter_passed");
            if (ev.payload.contains("errors") && ev.payload["errors"].is_array()) {
                for (const auto& e : ev.payload["errors"]) {
                    if (e.is_string()) pf.errors.push_back(e.get<std::string>());
                }
            }
            if (ev.payload.contains("allowlist") && ev.payload["allowlist"].is_array()) {
                for (const auto& a : ev.payload["allowlist"]) {
                    if (a.is_string()) pf.parsed_plan.allowlist.push_back(a.get<std::string>());
                }
            }
            pf.parsed_plan.acceptance_command = ev.payload.value("acceptance_command", std::string{});
            restored.prefilter = std::move(pf);
        } else if (ev.type == "intent_audit_approved" || ev.type == "intent_audit_rejected") {
            IntentAuditResult ia{};
            ia.approved = ev.payload.value("approved", ev.type == "intent_audit_approved");
            ia.summary = ev.payload.value("summary", std::string{});
            if (ev.payload.contains("violations") && ev.payload["violations"].is_array()) {
                for (const auto& v : ev.payload["violations"]) {
                    if (v.is_string()) ia.violations.push_back(v.get<std::string>());
                }
            }
            restored.intent_audit = std::move(ia);
        } else if (ev.type == "escalated" && ev.payload.contains("data") && ev.payload["data"].is_object()) {
            const auto& d = ev.payload["data"];
            EscalationReport rep{};
            if (d.contains("observed_facts") && d["observed_facts"].is_array()) {
                for (const auto& f : d["observed_facts"]) {
                    if (f.is_string()) rep.observed_facts.push_back(f.get<std::string>());
                }
            }
            rep.conflict_point = d.value("conflict_point", std::string{});
            rep.blocker = d.value("blocker", std::string{});
            restored.escalation = std::move(rep);
        } else if (ev.type == "delivery_report") {
            restored.delivery_report = DeliveryReport::from_json(ev.payload);
        } else if (ev.type == "template_instantiated") {
            if (ev.payload.contains("proposal_md") && ev.payload["proposal_md"].is_string()) {
                restored.proposal_md = ev.payload["proposal_md"].get<std::string>();
            }
            if (ev.payload.contains("runtime") && ev.payload["runtime"].is_string()) {
                restored.active_runtime = ev.payload["runtime"].get<std::string>();
            }
        }
    }

    if (restored.proposal_md.empty() && std::filesystem::exists(config_.workspace_root / "proposal.md")) {
        restored.proposal_md = read_text(config_.workspace_root / "proposal.md");
    }
    if (restored.plan_md.empty() && std::filesystem::exists(config_.workspace_root / "plan.md")) {
        restored.plan_md = read_text(config_.workspace_root / "plan.md");
    }

    restored.diff_preview = capture_git_diff_preview(config_.workspace_root);
    session_ = std::move(restored);
    active_log_ = std::make_unique<JsonlEventLog>(session_.jsonl_log_path, session_.run_id);
    sync_log_redactor_locked();
    refresh_workspace_info_locked();
    refresh_telemetry_locked();

    nlohmann::json ev_arr = nlohmann::json::array();
    for (const auto& ev : events) {
        ev_arr.push_back(ev.to_json());
    }
    return nlohmann::json{
        {"ok", true},
        {"state", session_.to_json()},
        {"events", std::move(ev_arr)},
    };
}

nlohmann::json ThermalHttpServer::handle_rename_session(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    const std::string id = body.value("session_id", session_.run_id);
    const std::string title = body.value("title", std::string{});
    if (!is_safe_session_id(id) || title.empty()) {
        return nlohmann::json{{"ok", false}, {"error", "Valid session_id and non-empty title required"}};
    }

    const auto log_path = runs_root_locked() / (id + ".jsonl");
    if (!std::filesystem::exists(log_path)) {
        return nlohmann::json{{"ok", false}, {"error", "Session not found"}};
    }
    if (id == session_.run_id) {
        session_.title = title;
        ensure_log_locked();
        active_log_->append("intent", "session_meta", session_.phase, session_.tier,
                            {{"title", title}, {"workspace_path", config_.workspace_root.generic_string()}});
    } else {
        JsonlEventLog log(log_path, id);
        log.append("intent", "session_meta", PhaseKind::Idle, std::nullopt,
                   {{"title", title}, {"workspace_path", config_.workspace_root.generic_string()}});
    }
    return nlohmann::json{{"ok", true}, {"session_id", id}, {"title", title}};
}

nlohmann::json ThermalHttpServer::handle_delete_session(const nlohmann::json& body) {
    std::lock_guard<std::mutex> lock(state_mu_);
    const std::string id = body.value("session_id", std::string{});
    if (!is_safe_session_id(id)) {
        return nlohmann::json{{"ok", false}, {"error", "Invalid session_id"}};
    }
    if (id == session_.run_id && session_.busy) {
        return nlohmann::json{{"ok", false}, {"error", "Cannot delete an actively running session"}};
    }
    const auto log_path = runs_root_locked() / (id + ".jsonl");
    std::error_code ec;
    const bool removed = std::filesystem::remove(log_path, ec);
    if (id == session_.run_id) {
        active_log_.reset();
        session_ = BridgeSessionState{};
        session_.tier = config_.planner_tier;
        session_.mock_mode = config_.mock_mode;
        refresh_workspace_info_locked();
    }
    return nlohmann::json{{"ok", removed}, {"error", removed ? std::string{} : "Session not found"}};
}

nlohmann::json ThermalHttpServer::handle_stop_run() {
    cancel_run_requested_.store(true);
    std::lock_guard<std::mutex> lock(state_mu_);
    session_.status_message = "Stopping...";
    return nlohmann::json{{"ok", true}, {"state", session_.to_json()}};
}

void ThermalHttpServer::run_intent_chat_turn(
    std::string run_id,
    std::string user_msg,
    bool generate_proposal,
    std::string tier_override) {
    EndpointConfig endpoint{};
    std::vector<IntentChatMessage> history;
    std::filesystem::path ws_root;
    std::string current_proposal;
    bool mock_mode = false;

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        history = session_.intent_messages;
        if (tier_override == "L1" || tier_override == "l1") {
            endpoint = settings_.resolve_l1_endpoint();
        } else if (tier_override == "L2" || tier_override == "l2") {
            endpoint = settings_.resolve_l2_endpoint();
        } else {
            endpoint = settings_.resolve_intent_endpoint();
        }
        ws_root = config_.workspace_root;
        current_proposal = session_.proposal_md;
        mock_mode = session_.mock_mode;
    }

    const std::string ws_summary = summarize_workspace_files(ws_root);
    std::string reply_text;
    std::string reasoning_text;
    std::uint64_t tok_in = 0;
    std::uint64_t tok_out = 0;
    std::int64_t latency_ms = 0;
    bool ok = true;
    std::string error_msg;

    if (mock_mode) {
        std::string lower_msg = user_msg;
        std::transform(lower_msg.begin(), lower_msg.end(), lower_msg.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        const bool wants_template = lower_msg.find("template") != std::string::npos &&
                                    (lower_msg.find("create") != std::string::npos ||
                                     lower_msg.find("save") != std::string::npos ||
                                     lower_msg.find("author") != std::string::npos ||
                                     lower_msg.find("reusable") != std::string::npos);
        const bool has_prior_assistant = std::any_of(
            history.begin(), history.end(), [](const IntentChatMessage& m) { return m.role == "assistant"; });

        if (wants_template) {
            reply_text =
                "Created a reusable parameterized Intent & Guarantee Template and saved it to `.thermal/templates/`:\n\n"
                "```template\n"
                "---\n"
                "slug: custom-guarantee-track\n"
                "title: Reusable Guarantee Track\n"
                "description: Parameterized proposal template with explicit invariants and verification command.\n"
                "track: custom\n"
                "params: goal=Fix target behavior | target_file=src/calc.py | acceptance_cmd=python tests/test_calc.py\n"
                "---\n"
                "# Proposal — {{goal}}\n\n"
                "## Objective\n"
                "{{goal}} in `{{target_file}}`.\n\n"
                "## Invariants\n"
                "- Preserve existing public interfaces and passing tests.\n\n"
                "## Non-Goals\n"
                "- Do not modify `proposal.md` or unrelated modules.\n\n"
                "## Acceptance\n"
                "- `{{acceptance_cmd}}` exits with code 0.\n"
                "```";
        } else if (!generate_proposal && !has_prior_assistant) {
            reply_text =
                "Before I lock in `proposal.md` for `" + ws_root.filename().string() +
                "`, let's align on 3 quick guarantees:\n\n"
                "1. **Scope & Data**: Which files or modules should stay strictly untouched? *(Default: only the minimal files needed for the fix.)*\n"
                "2. **Invariants**: Are there public API signatures, schemas, or security rules that must never regress? *(Default: preserve all existing exports and input safety.)*\n"
                "3. **Acceptance Proof**: Which command/check proves completion? *(Default: existing test suite exits with code 0.)*\n\n"
                "Reply with your answers (or click **Draft Proposal** to accept the recommended defaults).";
        } else {
            reply_text =
                "Aligned intent and guarantees against workspace `" + ws_root.filename().string() + "`.\n\n"
                "```markdown\n"
                "# Proposal\n\n"
                "## Objective\n" +
                user_msg +
                "\n\n## Invariants\n"
                "- Preserve existing public interfaces and passing tests.\n\n"
                "## Non-Goals\n"
                "- Do not modify `proposal.md` or unrelated modules.\n\n"
                "## Acceptance\n"
                "- Verification command exits with code 0.\n"
                "```";
        }
        push_stream_delta(run_id, "intent_chat_delta", {{"delta", reply_text}});
        tok_in = 95;
        tok_out = 65;
        latency_ms = 10;
    } else {
        LlmRequest req{};
        req.max_tokens = 2048;
        req.temperature = 0.2;
        std::string sys_prompt =
            std::string(kIntentCollaboratorPrompt) + "\n\n"
            "Workspace root: " + ws_root.generic_string() + "\nTop-level files:\n" + ws_summary;
        const std::string secret_hint = vault_.authorized_names_prompt_hint();
        if (!secret_hint.empty()) {
            sys_prompt += "\n" + secret_hint;
        }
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
                "Now produce the complete proposal.md in a ```markdown fenced block with ## Objective, ## Invariants, ## Non-Goals, and ## Acceptance.",
                "", "", nlohmann::json::array()});
        }

        StreamCallbacks cbs{};
        cbs.on_content_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "intent_chat_delta", {{"delta", d}});
        };
        cbs.on_reasoning_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "intent_reasoning_delta", {{"delta", d}});
        };

        OpenAiCompatClient client;
        const auto resp = client.chat_complete_stream(endpoint, req, cbs, &cancel_run_requested_);
        ok = resp.ok;
        reply_text = resp.content;
        reasoning_text = resp.reasoning_content;
        tok_in = resp.tokens_in;
        tok_out = resp.tokens_out;
        latency_ms = resp.latency_ms;
        error_msg = resp.error;
    }

    std::string saved_template_slug;
    if (ok) {
        if (auto tmpl_opt = IntentTemplateStore::extract_from_chat_reply(reply_text)) {
            IntentTemplateStore store(ws_root);
            IntentTemplate saved{};
            if (store.save(*tmpl_opt, &saved, nullptr)) {
                saved_template_slug = saved.slug;
            }
        }
    }

    std::lock_guard<std::mutex> lock(state_mu_);
    session_.busy = false;
    if (!ok) {
        session_.status_message = error_msg;
        active_log_->append("intent", "intent_chat_error", session_.phase, TierKind::L2,
                            {{"error", error_msg}, {"latency_ms", latency_ms}});
        refresh_telemetry_locked();
        return;
    }

    session_.intent_messages.push_back(IntentChatMessage{"assistant", reply_text, reasoning_text, utc_now_iso()});
    bool proposal_updated = false;
    if (auto extracted = extract_proposal_block(reply_text)) {
        session_.proposal_md = *extracted;
        write_text(config_.workspace_root / "proposal.md", session_.proposal_md);
        proposal_updated = true;
    }
    if (!saved_template_slug.empty()) {
        active_log_->append("intent", "template_saved", session_.phase, TierKind::L2,
                            {{"slug", saved_template_slug}, {"source", "intent_chat"}});
        session_.status_message = "Saved template '" + saved_template_slug + "'";
    } else {
        session_.status_message = proposal_updated ? "Proposal updated" : "Ready";
    }

    active_log_->append("intent", "intent_chat_turn", session_.phase, TierKind::L2,
                        {{"tokens_in", tok_in},
                         {"tokens_out", tok_out},
                         {"latency_ms", latency_ms},
                         {"model", endpoint.model},
                         {"user_message", user_msg},
                         {"assistant_reply", reply_text},
                         {"reasoning", reasoning_text},
                         {"proposal_updated", proposal_updated},
                         {"template_saved", saved_template_slug},
                         {"proposal_md", proposal_updated ? session_.proposal_md : std::string{}}});
    refresh_telemetry_locked();
}

nlohmann::json ThermalHttpServer::handle_intent_chat(const nlohmann::json& body) {
    const std::string user_msg = body.value("message", std::string{});
    const bool reset = body.value("reset", false);
    const bool generate_proposal = body.value("generate_proposal", false);
    const bool async_stream = body.value("stream", false);
    const std::string tier_override = body.value("tier", std::string{});

    if (user_msg.empty() && !generate_proposal) {
        return nlohmann::json{{"ok", false}, {"error", "Chat 'message' must be non-empty"}};
    }

    std::string run_id;
    std::string effective_msg;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.busy) {
            return nlohmann::json{{"ok", false}, {"error", "A run or chat turn is already in progress"}};
        }
        cancel_run_requested_.store(false);
        if (reset) {
            session_.intent_messages.clear();
        }
        ensure_log_locked();
        effective_msg = user_msg.empty()
            ? "Synthesize our discussion into a crisp proposal.md with ## Objective, ## Invariants, and ## Non-Goals inside a ```markdown block."
            : user_msg;
        if (session_.title == "New Session" || session_.title == session_.run_id) {
            session_.title = derive_title_from_text(effective_msg);
            active_log_->append("intent", "session_meta", session_.phase, session_.tier,
                                {{"title", session_.title},
                                 {"workspace_path", config_.workspace_root.generic_string()}});
        }
        session_.intent_messages.push_back(IntentChatMessage{"user", effective_msg, "", utc_now_iso()});
        session_.busy = true;
        session_.status_message = "Thinking...";
        run_id = session_.run_id;
    }

    if (async_stream) {
        launch_or_run(true, [this, run_id, effective_msg, generate_proposal, tier_override]() {
            run_intent_chat_turn(run_id, effective_msg, generate_proposal, tier_override);
        });
        std::lock_guard<std::mutex> lock(state_mu_);
        return nlohmann::json{{"ok", true}, {"streaming", true}, {"state", session_.to_json()}};
    }

    run_intent_chat_turn(run_id, effective_msg, generate_proposal, tier_override);

    std::lock_guard<std::mutex> lock(state_mu_);
    const bool ok = !session_.intent_messages.empty() && session_.intent_messages.back().role == "assistant";
    if (!ok) {
        return nlohmann::json{
            {"ok", false},
            {"error", session_.status_message},
            {"state", session_.to_json()},
        };
    }
    const auto& last = session_.intent_messages.back();
    const bool proposal_updated = !session_.proposal_md.empty() &&
                                  extract_proposal_block(last.content).has_value();
    return nlohmann::json{
        {"ok", true},
        {"reply", last.content},
        {"reasoning", last.reasoning},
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
    auto redactor = std::make_shared<SecretRedactor>(vault_.all_secret_pairs_for_redaction());
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    tools.set_secret_context(vault_.authorized_env_pairs(), redactor);
    tools.set_cancel_flag(&cancel_run_requested_);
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
                  {{"tool", "draft_plan"}, {"ok", true}, {"bytes", drafted_plan.size()}, {"plan_md", drafted_plan}});
    } else if (mock_mode) {
        (void)conflict_demo;
        drafted_plan =
            "## allowlist\n- src/calc.py\n\n"
            "## cited_files_and_symbols\n- src/calc.py: add\n\n"
            "## milestones_or_steps\n- Fix add() implementation in src/calc.py\n\n"
            "## acceptance_command\npython tests/test_calc.py\n";
        write_text(local_cfg.workspace_root / "plan.md", drafted_plan);
        append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, local_cfg.planner_tier,
                  {{"tool", "draft_plan"}, {"ok", true}, {"bytes", drafted_plan.size()}, {"plan_md", drafted_plan}});
    } else {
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
                    "\nInspect files with read_file/list_dir/glob/search_repo and call draft_plan.\n\n" + proposal_md,
                "", "", nlohmann::json::array()},
        };

        CircuitBreaker cb(local_cfg.budgets);
        bool plan_drafted = false;
        while (!plan_drafted && !stop_requested_.load() && !cancel_run_requested_.load()) {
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

            StreamCallbacks cbs{};
            cbs.on_content_delta = [&](const std::string& d) {
                push_stream_delta(run_id, "exec_text_delta", {{"delta", d}, {"phase", "Planning"}});
            };
            cbs.on_reasoning_delta = [&](const std::string& d) {
                push_stream_delta(run_id, "exec_reasoning_delta", {{"delta", d}, {"phase", "Planning"}});
            };

            const auto resp = real_client.chat_complete_stream(planner_ep, req, cbs, &cancel_run_requested_);
            cb.record_iteration(resp.tokens_in, resp.tokens_out);
            nlohmann::json tc_names = nlohmann::json::array();
            for (const auto& tc : resp.tool_calls) tc_names.push_back(tc.name);
            append_ev("execution", "llm_turn", PhaseKind::Planning, local_cfg.planner_tier,
                      {{"model", planner_ep.model},
                       {"tokens_in", resp.tokens_in},
                       {"tokens_out", resp.tokens_out},
                       {"latency_ms", resp.latency_ms},
                       {"content", resp.content},
                       {"reasoning", resp.reasoning_content},
                       {"tool_calls", std::move(tc_names)}});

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
                              {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments},
                               {"data", compact_tool_data_for_log("read_file", tr.data)}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
                } else if (tc.name == "list_dir") {
                    auto tr = tools.list_dir(tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", "list_dir"}, {"ok", tr.ok}, {"args", tc.arguments},
                               {"data", tr.data}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "list_dir", {}});
                } else if (tc.name == "glob") {
                    auto tr = tools.glob_files(tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", "glob"}, {"ok", tr.ok}, {"args", tc.arguments},
                               {"data", tr.data}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "glob", {}});
                } else if (tc.name == "search_repo" || tc.name == "grep") {
                    auto tr = tools.search_repo(tc.arguments);
                    append_ev("execution", "tool_call", PhaseKind::Planning, local_cfg.planner_tier,
                              {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments},
                               {"data", tr.data}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, tc.name, {}});
                } else if (tc.name == "run_cmd") {
                    auto tr = tools.run_cmd_planning(planning_tok, tc.arguments);
                    append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::Planning,
                              local_cfg.planner_tier,
                              {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments},
                               {"data", tr.data}, {"error", tr.error}});
                    msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
                } else if (tc.name == "draft_plan") {
                    auto [tr, pf_tok] = tools.draft_plan(std::move(planning_tok), tc.arguments);
                    drafted_plan = read_text(local_cfg.workspace_root / "plan.md");
                    append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, local_cfg.planner_tier,
                              {{"tool", "draft_plan"}, {"ok", tr.ok}, {"error", tr.error}, {"plan_md", drafted_plan}});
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
        if (cancel_run_requested_.load()) {
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = PhaseKind::Halted;
            session_.busy = false;
            session_.status_message = "Stopped by user.";
            refresh_telemetry_locked();
            return;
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

DeliveryReport ThermalHttpServer::run_post_execution_audit(
    const RunConfig& local_cfg,
    const std::string& proposal_md,
    const std::string& tier_label,
    const std::string& command,
    const CommandResult& cmd_res,
    const std::string& diff_preview,
    const std::string& exec_summary,
    bool mock_mode) {
    ExecutionEvidenceBundle bundle{};
    bundle.tier = tier_label;
    bundle.diff_summary = diff_preview;
    bundle.execution_summary = exec_summary;
    for (const auto& line : capture_git_status_lines(local_cfg.workspace_root)) {
        if (line.size() > 3) {
            std::string p = line.substr(3);
            std::replace(p.begin(), p.end(), '\\', '/');
            if (p.empty() || p == "plan.md" || p == "runs" || p.rfind("runs/", 0) == 0 ||
                p == ".thermal" || p.rfind(".thermal/", 0) == 0) {
                continue;
            }
            if (p == "proposal.md") {
                // Only flag proposal.md as modified during execution if its contents changed from the approved proposal.
                if (read_text(local_cfg.workspace_root / "proposal.md") == proposal_md) {
                    continue;
                }
            }
            bundle.changed_files.push_back(std::move(p));
        }
    }
    if (bundle.changed_files.empty()) {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (session_.prefilter) {
            bundle.changed_files = session_.prefilter->parsed_plan.allowlist;
        }
    }
    bundle.verification_commands.push_back(VerificationCommandEvidence{
        command,
        cmd_res.exit_code,
        cmd_res.stdout_text.substr(0, 600),
        cmd_res.stderr_text.substr(0, 400),
    });

    if (mock_mode) {
        DeterministicIntentAuditor det_auditor;
        return det_auditor.audit_delivery(proposal_md, bundle);
    }
    EndpointConfig audit_ep{};
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        audit_ep = settings_.resolve_intent_endpoint();
    }
    OpenAiCompatClient audit_client;
    LlmIntentAuditor llm_auditor(audit_client, audit_ep);
    return llm_auditor.audit_delivery(proposal_md, bundle);
}

void ThermalHttpServer::run_l1_execution(std::string run_id, bool conflict_demo, bool mock_mode) {
    RunConfig local_cfg{};
    ParsedPlan approved_plan{};
    std::string proposal_md;
    std::string plan_md;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        local_cfg = config_;
        approved_plan = session_.prefilter->parsed_plan;
        proposal_md = session_.proposal_md;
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
    auto redactor = std::make_shared<SecretRedactor>(vault_.all_secret_pairs_for_redaction());
    const auto authorized_env = vault_.authorized_env_pairs();
    const std::string secret_hint = vault_.authorized_names_prompt_hint();
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    tools.set_secret_context(authorized_env, redactor);
    tools.set_cancel_flag(&cancel_run_requested_);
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
                      {{"tool", "read_file"}, {"ok", r1.ok}, {"args", {{"path", "src/calc.py"}}},
                       {"data", compact_tool_data_for_log("read_file", r1.data)}});
            append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                      {{"tool", "read_file"}, {"ok", r2.ok}, {"args", {{"path", "src/helper.py"}}},
                       {"data", compact_tool_data_for_log("read_file", r2.data)}});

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
                  {{"tool", "read_file"}, {"ok", rf.ok}, {"args", {{"path", "src/calc.py"}}},
                   {"data", compact_tool_data_for_log("read_file", rf.data)}});
        auto ef = tools.edit_file(exec_l1, {
            {"path", "src/calc.py"},
            {"old_text", "return a - b"},
            {"new_text", "return a + b"},
        });
        append_ev("execution", ef.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL1, TierKind::L1,
                  {{"tool", "edit_file"}, {"ok", ef.ok}, {"error", ef.error},
                   {"args", {{"path", "src/calc.py"}}}, {"data", ef.data}});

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
                   {"stderr", cmd_res.stderr_text},
                   {"duration_ms", cmd_res.duration_ms}});

        const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
        if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
            const auto report = run_post_execution_audit(
                local_cfg, proposal_md, "L1", cmd_req.command, cmd_res, diff,
                "Mock L1 execution verified.", true);
            append_ev("intent", "delivery_report", ver_tok.kind(), TierKind::L1, report.to_json());
            auto done = StateMachine::mark_completed(std::move(ver_tok));
            append_ev("execution", "run_finished", done.kind(), TierKind::L1,
                      {{"exit_code", 0}, {"delivery_verdict", report.verdict}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = done.kind();
            session_.diff_preview = diff;
            session_.delivery_report = report;
            session_.busy = false;
            session_.status_message = "Completed cleanly on Tier L1 (" + report.verdict + ").";
            refresh_telemetry_locked();
        } else {
            auto halted = StateMachine::halt(std::move(ver_tok));
            append_ev("execution", "circuit_breaker_halt", halted.kind(), TierKind::L1,
                      {{"reason", "verification_failed"}, {"exit_code", cmd_res.exit_code}});
            std::lock_guard<std::mutex> lock(state_mu_);
            session_.phase = halted.kind();
            session_.diff_preview = diff;
            session_.busy = false;
            session_.status_message = "Verification failed.";
            refresh_telemetry_locked();
        }
        return;
    }

    // Real streaming L1 execution loop
    OpenAiCompatClient real_client;
    CircuitBreaker cb(local_cfg.budgets);
    std::vector<ChatMessage> msgs{
        ChatMessage{"developer",
                    std::string(kL1SystemPrompt) +
                        (secret_hint.empty() ? std::string{} : ("\n" + secret_hint)),
                    "", "", nlohmann::json::array()},
        ChatMessage{"user",
                    "[PHASE:EXECUTING:L1]\nExecute approved plan.md strictly within allowlist.\n\n" + plan_md,
                    "", "", nlohmann::json::array()},
    };

    while (!stop_requested_.load() && !cancel_run_requested_.load()) {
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

        StreamCallbacks cbs{};
        cbs.on_content_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "exec_text_delta", {{"delta", d}, {"phase", "ExecutingL1"}});
        };
        cbs.on_reasoning_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "exec_reasoning_delta", {{"delta", d}, {"phase", "ExecutingL1"}});
        };

        const auto resp = real_client.chat_complete_stream(local_cfg.l1, req, cbs, &cancel_run_requested_);
        cb.record_iteration(resp.tokens_in, resp.tokens_out);
        nlohmann::json tc_names = nlohmann::json::array();
        for (const auto& tc : resp.tool_calls) tc_names.push_back(tc.name);
        append_ev("execution", "llm_turn", PhaseKind::ExecutingL1, TierKind::L1,
                  {{"model", local_cfg.l1.model},
                   {"tokens_in", resp.tokens_in},
                   {"tokens_out", resp.tokens_out},
                   {"latency_ms", resp.latency_ms},
                   {"content", resp.content},
                   {"reasoning", resp.reasoning_content},
                   {"tool_calls", std::move(tc_names)}});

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
            cmd_req.scrub_env = true;
            cmd_req.extra_env = authorized_env;
            cmd_req.cancel_flag = &cancel_run_requested_;
            SandboxPolicy ver_pol{};
            ver_pol.mode = local_cfg.command_policy.execution_mode;
            ver_pol.strict_mode = local_cfg.command_policy.strict_mode;
            ver_pol.allow_network = local_cfg.command_policy.allow_network;
            ver_pol.deny_patterns = local_cfg.command_policy.deny_patterns;
            ver_pol.ask_patterns = local_cfg.command_policy.ask_patterns;
            ver_pol.allow_patterns = local_cfg.command_policy.executing_allowlist;
            cmd_req.policy_override = ver_pol;
            auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);
            if (redactor && !redactor->empty()) {
                cmd_res.stdout_text = redactor->redact_string(cmd_res.stdout_text);
                cmd_res.stderr_text = redactor->redact_string(cmd_res.stderr_text);
            }
            append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L1,
                      {{"command", cmd_req.command},
                       {"allowed", cmd_res.allowed},
                       {"exit_code", cmd_res.exit_code},
                       {"isolation_level", std::string(to_string(cmd_res.isolation_level))},
                       {"sandbox_backend", cmd_res.sandbox_backend},
                       {"stdout", cmd_res.stdout_text},
                       {"stderr", cmd_res.stderr_text},
                       {"duration_ms", cmd_res.duration_ms}});

            const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
            if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
                {
                    std::lock_guard<std::mutex> lock(state_mu_);
                    session_.status_message = "Running Post-Execution Intent Verification...";
                }
                const auto report = run_post_execution_audit(
                    local_cfg, proposal_md, "L1", cmd_req.command, cmd_res, diff, resp.content, false);
                append_ev("intent", "delivery_report", ver_tok.kind(), TierKind::L1, report.to_json());
                auto done = StateMachine::mark_completed(std::move(ver_tok));
                append_ev("execution", "run_finished", done.kind(), TierKind::L1,
                          {{"exit_code", 0}, {"summary", resp.content}, {"delivery_verdict", report.verdict}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = done.kind();
                session_.diff_preview = diff;
                session_.delivery_report = report;
                session_.busy = false;
                session_.status_message = "Completed cleanly on Tier L1 (" + report.verdict + ").";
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
                          {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", compact_tool_data_for_log("read_file", tr.data)}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "list_dir") {
                auto tr = tools.list_dir(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", "list_dir"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "list_dir", {}});
            } else if (tc.name == "glob") {
                auto tr = tools.glob_files(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", "glob"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "glob", {}});
            } else if (tc.name == "search_repo" || tc.name == "grep") {
                auto tr = tools.search_repo(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                          {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, tc.name, {}});
            } else if (tc.name == "edit_file" || tc.name == "write_file") {
                auto tr = tools.edit_file(exec_l1, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL1,
                          TierKind::L1,
                          {{"tool", tc.name}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, tc.name, {}});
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

    if (cancel_run_requested_.load()) {
        std::lock_guard<std::mutex> lock(state_mu_);
        session_.phase = PhaseKind::Halted;
        session_.busy = false;
        session_.status_message = "Stopped by user.";
        refresh_telemetry_locked();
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
    auto redactor = std::make_shared<SecretRedactor>(vault_.all_secret_pairs_for_redaction());
    const auto authorized_env = vault_.authorized_env_pairs();
    const std::string secret_hint = vault_.authorized_names_prompt_hint();
    AtomicToolRuntime tools(local_cfg.workspace_root, local_cfg.command_policy, runner);
    tools.set_secret_context(authorized_env, redactor);
    tools.set_cancel_flag(&cancel_run_requested_);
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
                  {{"tool", "update_plan"}, {"ok", upd_res.ok}, {"plan_md", updated_plan}});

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
                  {{"tool", "edit_file"}, {"ok", e1.ok}, {"args", {{"path", "src/helper.py"}}}, {"data", e1.data}});
        append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                  {{"tool", "edit_file"}, {"ok", e2.ok}, {"args", {{"path", "src/calc.py"}}}, {"data", e2.data}});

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
                   {"stderr", cmd_res.stderr_text},
                   {"duration_ms", cmd_res.duration_ms}});

        const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
        std::optional<DeliveryReport> report_opt;
        if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
            report_opt = run_post_execution_audit(
                local_cfg, proposal_md, "L2", cmd_req.command, cmd_res, diff,
                "Mock L2 elevated execution verified.", true);
            append_ev("intent", "delivery_report", ver_tok.kind(), TierKind::L2, report_opt->to_json());
        }
        std::lock_guard<std::mutex> lock(state_mu_);
        session_.plan_md = updated_plan;
        session_.prefilter = pf_res;
        session_.intent_audit = audit_res;
        session_.diff_preview = diff;
        if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
            auto done = StateMachine::mark_completed(std::move(ver_tok));
            session_.phase = done.kind();
            session_.delivery_report = report_opt;
            active_log_->append("execution", "run_finished", done.kind(), TierKind::L2,
                                {{"exit_code", 0},
                                 {"delivery_verdict", report_opt ? report_opt->verdict : std::string{"PASS"}}});
            session_.status_message = "Completed cleanly on Tier L2 (" +
                                      (report_opt ? report_opt->verdict : std::string{"PASS"}) + ").";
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

    // Real streaming L2 execution loop
    OpenAiCompatClient real_client;
    LlmIntentAuditor llm_auditor(real_client, local_cfg.l2);
    CircuitBreaker cb(local_cfg.budgets);
    std::vector<ChatMessage> msgs{
        ChatMessage{"developer",
                    std::string(kL2SystemPrompt) +
                        (secret_hint.empty() ? std::string{} : ("\n" + secret_hint)),
                    "", "", nlohmann::json::array()},
        ChatMessage{
            "user",
            "[PHASE:EXECUTING:L2]\nEscalation report: " +
                (escalation ? escalation->to_json().dump() : std::string("{}")) +
                "\nProposal:\n" + proposal_md +
                "\nDiagnose, call update_plan if needed, edit files within allowlist, and complete.",
            "", "", nlohmann::json::array()},
    };

    while (!stop_requested_.load() && !cancel_run_requested_.load()) {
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

        StreamCallbacks cbs{};
        cbs.on_content_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "exec_text_delta", {{"delta", d}, {"phase", "ExecutingL2"}});
        };
        cbs.on_reasoning_delta = [&](const std::string& d) {
            push_stream_delta(run_id, "exec_reasoning_delta", {{"delta", d}, {"phase", "ExecutingL2"}});
        };

        const auto resp = real_client.chat_complete_stream(local_cfg.l2, req, cbs, &cancel_run_requested_);
        cb.record_iteration(resp.tokens_in, resp.tokens_out);
        nlohmann::json tc_names = nlohmann::json::array();
        for (const auto& tc : resp.tool_calls) tc_names.push_back(tc.name);
        append_ev("execution", "llm_turn", PhaseKind::ExecutingL2, TierKind::L2,
                  {{"model", local_cfg.l2.model},
                   {"tokens_in", resp.tokens_in},
                   {"tokens_out", resp.tokens_out},
                   {"latency_ms", resp.latency_ms},
                   {"content", resp.content},
                   {"reasoning", resp.reasoning_content},
                   {"tool_calls", std::move(tc_names)}});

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
            cmd_req.scrub_env = true;
            cmd_req.extra_env = authorized_env;
            cmd_req.cancel_flag = &cancel_run_requested_;
            SandboxPolicy ver_pol{};
            ver_pol.mode = local_cfg.command_policy.execution_mode;
            ver_pol.strict_mode = local_cfg.command_policy.strict_mode;
            ver_pol.allow_network = local_cfg.command_policy.allow_network;
            ver_pol.deny_patterns = local_cfg.command_policy.deny_patterns;
            ver_pol.ask_patterns = local_cfg.command_policy.ask_patterns;
            ver_pol.allow_patterns = local_cfg.command_policy.executing_allowlist;
            cmd_req.policy_override = ver_pol;
            auto cmd_res = runner.run(cmd_req, local_cfg.command_policy.executing_allowlist);
            if (redactor && !redactor->empty()) {
                cmd_res.stdout_text = redactor->redact_string(cmd_res.stdout_text);
                cmd_res.stderr_text = redactor->redact_string(cmd_res.stderr_text);
            }
            append_ev("execution", "verification_result", ver_tok.kind(), TierKind::L2,
                      {{"command", cmd_req.command},
                       {"allowed", cmd_res.allowed},
                       {"exit_code", cmd_res.exit_code},
                       {"isolation_level", std::string(to_string(cmd_res.isolation_level))},
                       {"sandbox_backend", cmd_res.sandbox_backend},
                       {"stdout", cmd_res.stdout_text},
                       {"stderr", cmd_res.stderr_text},
                       {"duration_ms", cmd_res.duration_ms}});

            const auto diff = capture_git_diff_preview(local_cfg.workspace_root);
            if (cmd_res.allowed && !cmd_res.timed_out && cmd_res.exit_code == 0) {
                {
                    std::lock_guard<std::mutex> lock(state_mu_);
                    session_.status_message = "Running Post-Execution Intent Verification...";
                }
                const auto report = run_post_execution_audit(
                    local_cfg, proposal_md, "L2", cmd_req.command, cmd_res, diff, resp.content, false);
                append_ev("intent", "delivery_report", ver_tok.kind(), TierKind::L2, report.to_json());
                auto done = StateMachine::mark_completed(std::move(ver_tok));
                append_ev("execution", "run_finished", done.kind(), TierKind::L2,
                          {{"exit_code", 0}, {"summary", resp.content}, {"delivery_verdict", report.verdict}});
                std::lock_guard<std::mutex> lock(state_mu_);
                session_.phase = done.kind();
                session_.diff_preview = diff;
                session_.delivery_report = report;
                session_.busy = false;
                session_.status_message = "Completed cleanly on Tier L2 (" + report.verdict + ").";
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
                          {{"tool", "read_file"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", compact_tool_data_for_log("read_file", tr.data)}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "read_file", {}});
            } else if (tc.name == "list_dir") {
                auto tr = tools.list_dir(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                          {{"tool", "list_dir"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "list_dir", {}});
            } else if (tc.name == "glob") {
                auto tr = tools.glob_files(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                          {{"tool", "glob"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "glob", {}});
            } else if (tc.name == "search_repo" || tc.name == "grep") {
                auto tr = tools.search_repo(tc.arguments);
                append_ev("execution", "tool_call", PhaseKind::ExecutingL2, TierKind::L2,
                          {{"tool", "search_repo"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, tc.name, {}});
            } else if (tc.name == "edit_file" || tc.name == "write_file") {
                auto tr = tools.edit_file(exec_l2, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL2,
                          TierKind::L2,
                          {{"tool", tc.name}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, tc.name, {}});
            } else if (tc.name == "run_cmd") {
                auto tr = tools.run_cmd_executing(exec_l2, tc.arguments);
                append_ev("execution", tr.ok ? "tool_call" : "tool_blocked", PhaseKind::ExecutingL2,
                          TierKind::L2,
                          {{"tool", "run_cmd"}, {"ok", tr.ok}, {"args", tc.arguments},
                           {"data", tr.data}, {"error", tr.error}});
                msgs.push_back(ChatMessage{"tool", tr.to_json().dump(), tc.id, "run_cmd", {}});
            } else if (tc.name == "update_plan") {
                auto [tr, pf_tok] = tools.update_plan(std::move(exec_l2), tc.arguments);
                const std::string updated_md = read_text(local_cfg.workspace_root / "plan.md");
                append_ev("execution", "tool_call", PhaseKind::PreFilterCheck, TierKind::L2,
                          {{"tool", "update_plan"}, {"ok", tr.ok}, {"plan_md", updated_md}});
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

    if (cancel_run_requested_.load()) {
        std::lock_guard<std::mutex> lock(state_mu_);
        session_.phase = PhaseKind::Halted;
        session_.busy = false;
        session_.status_message = "Stopped by user.";
        refresh_telemetry_locked();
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
        cancel_run_requested_.store(false);
        const auto saved_chat = session_.intent_messages;
        const auto saved_title = session_.title;
        const auto saved_run_id = session_.run_id;
        session_ = BridgeSessionState{};
        session_.intent_messages = saved_chat;
        session_.run_id = body.value("run_id", saved_run_id.empty() ? make_session_run_id() : saved_run_id);
        session_.title = (saved_title.empty() || saved_title == "New Session")
            ? derive_title_from_text(content)
            : saved_title;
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
                             {"content", content},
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
        cancel_run_requested_.store(false);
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
        cancel_run_requested_.store(false);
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
            {"version", "0.3.0"},
            {"bind", "127.0.0.1"},
            {"sandbox", probe_os_sandbox_capabilities().to_json()},
        };
        res.set_content(j.dump(), "application/json");
    });

    server_.Get("/api/sandbox", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_get_sandbox().dump(), "application/json");
    });

    server_.Get("/api/secrets", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_list_secrets().dump(), "application/json");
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

    server_.Get("/api/sessions", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_list_sessions().dump(), "application/json");
    });

    server_.Get("/api/templates", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_list_templates().dump(), "application/json");
    });

    server_.Get("/api/workspace/tree", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        const std::string rel = req.has_param("path") ? req.get_param_value("path") : std::string{};
        const auto reply = handle_workspace_tree(rel);
        res.status = reply.value("ok", false) ? 200 : 400;
        res.set_content(reply.dump(), "application/json");
    });

    server_.Get("/api/workspace/file", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        const std::string rel = req.has_param("path") ? req.get_param_value("path") : std::string{};
        const auto reply = handle_workspace_file(rel);
        res.status = reply.value("ok", false) ? 200 : 400;
        res.set_content(reply.dump(), "application/json");
    });

    server_.Get("/api/workspace/git", [this](const httplib::Request& req, httplib::Response& res) {
        apply_local_cors(req, res);
        res.set_content(handle_workspace_git().dump(), "application/json");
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
    bind_post("/api/secrets", [this](const nlohmann::json& b) { return handle_set_secret(b); });
    bind_post("/api/secrets/toggle", [this](const nlohmann::json& b) { return handle_toggle_secret(b); });
    bind_post("/api/secrets/delete", [this](const nlohmann::json& b) { return handle_delete_secret(b); });
    bind_post("/api/docs", [this](const nlohmann::json& b) { return handle_save_docs(b); });
    bind_post("/api/templates", [this](const nlohmann::json& b) { return handle_save_template(b); });
    bind_post("/api/templates/delete", [this](const nlohmann::json& b) { return handle_delete_template(b); });
    bind_post("/api/templates/instantiate", [this](const nlohmann::json& b) { return handle_instantiate_template(b); });
    bind_post("/api/sessions", [this](const nlohmann::json& b) { return handle_new_session(b); });
    bind_post("/api/sessions/load", [this](const nlohmann::json& b) { return handle_load_session(b); });
    bind_post("/api/sessions/rename", [this](const nlohmann::json& b) { return handle_rename_session(b); });
    bind_post("/api/sessions/delete", [this](const nlohmann::json& b) { return handle_delete_session(b); });
    bind_post("/api/stop", [this](const nlohmann::json&) { return handle_stop_run(); });
    bind_post("/api/intent/chat", [this](const nlohmann::json& b) { return handle_intent_chat(b); });
    bind_post("/api/proposal", [this](const nlohmann::json& b) { return handle_push_proposal(b); });
    bind_post("/api/verify", [this](const nlohmann::json& b) { return handle_verify_plan(b); });
    bind_post("/api/plan/approve", [this](const nlohmann::json& b) { return handle_approve_plan(b); });
    bind_post("/api/plan/reject", [this](const nlohmann::json& b) { return handle_reject_plan(b); });
    bind_post("/api/escalate/l2", [this](const nlohmann::json& b) { return handle_escalate_l2(b); });
    bind_post("/api/rollback", [this](const nlohmann::json& b) { return handle_rollback(b); });

    // One-way SSE stream tailing runs/<run_id>.jsonl + live ephemeral streaming token deltas.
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
            std::uint64_t last_stream_id{0};
            std::string active_run_id;
            int idle_ticks{0};
        };
        auto tail = std::make_shared<TailState>();
        tail->last_seq = after_seq;
        {
            std::lock_guard<std::mutex> lock(stream_mu_);
            tail->last_stream_id = next_stream_id_ > 0 ? next_stream_id_ - 1 : 0;
        }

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
                // 1. Flush live ephemeral streaming deltas FIRST so deltas always precede final turn events
                if (!snapshot_only) {
                    std::vector<EphemeralStreamFrame> deltas;
                    {
                        std::lock_guard<std::mutex> lock(stream_mu_);
                        for (const auto& f : stream_ring_) {
                            if (f.id > tail->last_stream_id && (f.run_id.empty() || f.run_id == run_id)) {
                                deltas.push_back(f);
                            }
                        }
                        if (!deltas.empty()) {
                            tail->last_stream_id = deltas.back().id;
                        }
                    }
                    for (const auto& d : deltas) {
                        nlohmann::json ev_json{
                            {"seq", 0},
                            {"ts", utc_now_iso()},
                            {"run_id", d.run_id},
                            {"stream", d.type.rfind("intent_", 0) == 0 ? "intent" : "execution"},
                            {"type", d.type},
                            {"phase", d.data.value("phase", std::string{})},
                            {"tier", ""},
                            {"payload", d.data},
                        };
                        const std::string frame =
                            "event: " + d.type + "\n" +
                            "data: " + ev_json.dump() + "\n\n";
                        if (!sink.write(frame.data(), frame.size())) {
                            return false;
                        }
                        sent_any = true;
                    }
                }

                // 2. Flush durable JSONL events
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
                    if (tail->idle_ticks >= 30) {
                        tail->idle_ticks = 0;
                        const std::string hb = ": heartbeat\n\n";
                        if (!sink.write(hb.data(), hb.size())) {
                            return false;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(60));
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
    cancel_run_requested_.store(true);
    server_.stop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    join_worker_if_finished();
    running_.store(false);
}

}  // namespace thermal
