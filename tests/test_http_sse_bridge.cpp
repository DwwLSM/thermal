#include <atomic>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/http_server.hpp"
#include "thermal/sandbox.hpp"

using namespace thermal;

namespace {

void write_file(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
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

}  // namespace

int main() {
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_http_sse";
    const auto cfg_dir = std::filesystem::temp_directory_path() / "thermal_test_http_cfg";
    remove_dir_force(ws);
    remove_dir_force(cfg_dir);
    std::filesystem::create_directories(ws / "src");
    std::filesystem::create_directories(ws / "tests");

    write_file(ws / "src" / "helper.py", "def normalize(x: int) -> int:\n    return x * 0\n");
    write_file(ws / "src" / "calc.py",
               "from src.helper import normalize\n\n"
               "def add(a: int, b: int) -> int:\n    return normalize(a) - normalize(b)\n");
    write_file(ws / "tests" / "test_calc.py",
               "import sys\nfrom pathlib import Path\n"
               "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
               "from src.calc import add\n"
               "assert add(2, 3) == 5\n"
               "print('OK')\n");

    git_exec(ws, "init -b main");
    git_exec(ws, "config core.autocrlf false");
    git_exec(ws, "config user.name thermal-sse");
    git_exec(ws, "config user.email thermal-sse@local");
    git_exec(ws, "add -A");
    git_exec(ws, "commit -m baseline");

    // Local OpenAI-compatible stub server to verify real HTTP /api/config/test and /api/intent/chat!
    httplib::Server llm_srv;
    std::atomic<int> llm_calls{0};
    llm_srv.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        ++llm_calls;
        const auto body = nlohmann::json::parse(req.body);
        std::string all;
        for (const auto& m : body["messages"]) {
            if (m.contains("content") && m["content"].is_string()) {
                all += m["content"].get<std::string>() + "\n";
            }
        }
        std::string reply_content = "OK";
        if (all.find("Intent collaborator") != std::string::npos) {
            reply_content =
                "Here is the scoped proposal:\n\n"
                "```markdown\n"
                "# Proposal\n\n"
                "## Objective\nFix add(a, b) so tests pass.\n\n"
                "## Non-Goals\n- Do not touch `proposal.md`.\n"
                "```";
        }
        nlohmann::json out{
            {"id", "chatcmpl-local-stub"},
            {"choices",
             nlohmann::json::array({{
                 {"index", 0},
                 {"finish_reason", "stop"},
                 {"message", {{"role", "assistant"}, {"content", reply_content}}},
             }})},
            {"usage", {{"prompt_tokens", 40}, {"completion_tokens", 20}}},
        };
        res.set_content(out.dump(), "application/json");
    });
    const int llm_port = llm_srv.bind_to_any_port("127.0.0.1");
    assert(llm_port > 0);
    std::thread llm_thread([&]() { llm_srv.listen_after_bind(); });

    RunConfig cfg{};
    cfg.workspace_root = ws;
    cfg.runs_dir = ws / "runs";
    cfg.mock_mode = false;

    ThermalHttpServer srv(cfg, {}, cfg_dir / "config.json");
    const int port = srv.start_async(0);
    assert(port > 0);

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(10, 0);

    // 1. Health check (strictly 127.0.0.1)
    auto health = cli.Get("/api/health");
    assert(health && health->status == 200);
    auto hj = nlohmann::json::parse(health->body);
    assert(hj["ok"] == true);
    assert(hj["bind"] == "127.0.0.1");

    // 2. POST /api/config + GET /api/config (secret must be masked, persisted to OS config path)
    const std::string llm_base_url = "http://127.0.0.1:" + std::to_string(llm_port) + "/v1";
    auto post_cfg = cli.Post(
        "/api/config",
        nlohmann::json{
            {"base_url", llm_base_url},
            {"api_key", "sk-workbench-secret-4321"},
            {"l1_model", "local-l1"},
            {"l2_model", "local-l2"},
            {"mock_mode", false},
        }.dump(),
        "application/json");
    assert(post_cfg && post_cfg->status == 200);
    assert(post_cfg->body.find("sk-workbench-secret-4321") == std::string::npos);

    auto get_cfg = cli.Get("/api/config");
    assert(get_cfg && get_cfg->status == 200);
    assert(get_cfg->body.find("sk-workbench-secret-4321") == std::string::npos);
    auto cj = nlohmann::json::parse(get_cfg->body);
    assert(cj["config"]["l2"]["has_api_key"] == true);
    assert(cj["config"]["l2"]["api_key_masked"] == "sk-****4321");
    assert(std::filesystem::exists(cfg_dir / "config.json"));

    // 3. POST /api/config/test (live connectivity probe against local OpenAI-compat server)
    auto test_cfg = cli.Post("/api/config/test", nlohmann::json{{"tier", "l2"}}.dump(), "application/json");
    assert(test_cfg && test_cfg->status == 200);
    auto tj = nlohmann::json::parse(test_cfg->body);
    assert(tj["ok"] == true);
    assert(tj["http_status"] == 200);
    assert(tj["reply_preview"] == "OK");

    // 4. POST /api/workspace validates directory + Git repo status
    auto ws_res = cli.Post("/api/workspace", nlohmann::json{{"path", ws.generic_string()}}.dump(),
                           "application/json");
    assert(ws_res && ws_res->status == 200);
    auto wj = nlohmann::json::parse(ws_res->body);
    assert(wj["ok"] == true);
    assert(wj["workspace"]["exists"] == true);
    assert(wj["workspace"]["is_git_repo"] == true);
    assert(wj["workspace"]["is_clean"] == true);

    auto bad_ws = cli.Post("/api/workspace", nlohmann::json{{"path", "Z:/nonexistent_thermal_dir_xyz"}}.dump(),
                           "application/json");
    assert(bad_ws && bad_ws->status == 400);

    // 5. POST /api/intent/chat uses real configured OpenAI client & extracts proposal.md
    auto chat_res = cli.Post(
        "/api/intent/chat",
        nlohmann::json{{"message", "Help me fix add() in calc.py"}, {"generate_proposal", true}}.dump(),
        "application/json");
    assert(chat_res && chat_res->status == 200);
    auto chj = nlohmann::json::parse(chat_res->body);
    assert(chj["ok"] == true);
    assert(chj["proposal_updated"] == true);
    assert(chj["state"]["proposal_md"].get<std::string>().find("# Proposal") != std::string::npos);
    assert(llm_calls.load() >= 2);

    // 6. Push proposal (conflict_demo + mock_mode override) -> Approve -> Escalate to L2 -> SSE -> Rollback
    auto push_res = cli.Post(
        "/api/proposal",
        nlohmann::json{
            {"content", chj["state"]["proposal_md"]},
            {"conflict_demo", true},
            {"mock_mode", true},
        }.dump(),
        "application/json");
    assert(push_res && push_res->status == 200);
    auto pj = nlohmann::json::parse(push_res->body);
    assert(pj["ok"] == true);
    assert(pj["state"]["phase"] == "IntentAudit");

    auto approve_res = cli.Post("/api/plan/approve", "{}", "application/json");
    assert(approve_res && approve_res->status == 200);
    auto aj = nlohmann::json::parse(approve_res->body);
    assert(aj["state"]["phase"] == "Escalated");
    assert(aj["state"].contains("escalation"));

    auto l2_res = cli.Post("/api/escalate/l2", "{}", "application/json");
    assert(l2_res && l2_res->status == 200);
    auto lj = nlohmann::json::parse(l2_res->body);
    assert(lj["state"]["phase"] == "Completed");
    assert(lj["state"]["telemetry"]["exit_code"] == 0);

    std::string sse_body;
    auto sse_res = cli.Get("/api/events?once=1", [&](const char* data, std::size_t len) {
        sse_body.append(data, len);
        return true;
    });
    assert(sse_res && sse_res->status == 200);
    assert(sse_res->get_header_value("Content-Type").find("text/event-stream") != std::string::npos);
    assert(sse_body.find("event: proposal_pushed") != std::string::npos);
    assert(sse_body.find("event: escalated") != std::string::npos);
    assert(sse_body.find("event: run_finished") != std::string::npos);

    auto rb_res = cli.Post("/api/rollback", "{}", "application/json");
    assert(rb_res && rb_res->status == 200);
    auto rbj = nlohmann::json::parse(rb_res->body);
    assert(rbj["ok"] == true);

    // 7. Workspace tree, file read, git status/diff, docs save, and multi-session persistence APIs
    auto tree_res = cli.Get("/api/workspace/tree");
    assert(tree_res && tree_res->status == 200);
    auto trj = nlohmann::json::parse(tree_res->body);
    assert(trj["ok"] == true);
    assert(trj["entries"].is_array() && !trj["entries"].empty());

    auto file_res = cli.Get("/api/workspace/file?path=src/calc.py");
    assert(file_res && file_res->status == 200);
    auto fj = nlohmann::json::parse(file_res->body);
    assert(fj["ok"] == true);
    assert(fj["content"].get<std::string>().find("def add") != std::string::npos);

    auto git_res = cli.Get("/api/workspace/git");
    assert(git_res && git_res->status == 200);
    auto gj = nlohmann::json::parse(git_res->body);
    assert(gj["ok"] == true);
    assert(gj["workspace"]["is_git_repo"] == true);

    auto docs_res = cli.Post(
        "/api/docs",
        nlohmann::json{{"doc", "proposal"}, {"content", "# Proposal\n\n## Objective\nEdited in drawer\n"}}.dump(),
        "application/json");
    assert(docs_res && docs_res->status == 200);
    assert(nlohmann::json::parse(docs_res->body)["ok"] == true);

    auto sessions_res = cli.Get("/api/sessions");
    assert(sessions_res && sessions_res->status == 200);
    auto sj = nlohmann::json::parse(sessions_res->body);
    assert(sj["ok"] == true);
    assert(sj["sessions"].is_array() && !sj["sessions"].empty());
    const std::string first_sid = sj["sessions"][0]["id"].get<std::string>();

    auto new_sess = cli.Post("/api/sessions", nlohmann::json{{"title", "Second Session"}}.dump(), "application/json");
    assert(new_sess && new_sess->status == 200);
    auto nsj = nlohmann::json::parse(new_sess->body);
    assert(nsj["ok"] == true);
    const std::string second_sid = nsj["state"]["run_id"].get<std::string>();
    assert(second_sid != first_sid);

    auto ren_res = cli.Post(
        "/api/sessions/rename",
        nlohmann::json{{"session_id", second_sid}, {"title", "Renamed Session"}}.dump(),
        "application/json");
    assert(ren_res && ren_res->status == 200);

    auto load_res = cli.Post(
        "/api/sessions/load",
        nlohmann::json{{"session_id", first_sid}}.dump(),
        "application/json");
    assert(load_res && load_res->status == 200);
    auto ldj = nlohmann::json::parse(load_res->body);
    assert(ldj["ok"] == true);
    assert(ldj["state"]["run_id"] == first_sid);

    auto del_res = cli.Post(
        "/api/sessions/delete",
        nlohmann::json{{"session_id", second_sid}}.dump(),
        "application/json");
    assert(del_res && del_res->status == 200);

    // 8. Verify CORS & Private Network Access headers for https://dwwlsm.github.io
    httplib::Headers pages_headers{
        {"Origin", "https://dwwlsm.github.io"},
        {"Access-Control-Request-Private-Network", "true"},
    };
    auto cors_opt = cli.Options("/api/health", pages_headers);
    assert(cors_opt && cors_opt->status == 204);
    assert(cors_opt->get_header_value("Access-Control-Allow-Origin") == "https://dwwlsm.github.io");
    assert(cors_opt->get_header_value("Access-Control-Allow-Private-Network") == "true");

    auto cors_health = cli.Get("/api/health", pages_headers);
    assert(cors_health && cors_health->status == 200);
    assert(cors_health->get_header_value("Access-Control-Allow-Origin") == "https://dwwlsm.github.io");

    srv.stop();
    llm_srv.stop();
    llm_thread.join();
    remove_dir_force(ws);
    remove_dir_force(cfg_dir);
    std::cout << "test_http_sse_bridge PASSED\n";
    return 0;
}
