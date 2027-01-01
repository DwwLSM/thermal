#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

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
    remove_dir_force(ws);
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

    RunConfig cfg{};
    cfg.workspace_root = ws;
    cfg.runs_dir = ws / "runs";
    cfg.mock_mode = true;

    ThermalHttpServer srv(cfg);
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

    // 2. Push proposal with conflict_demo=true
    auto push_res = cli.Post(
        "/api/proposal",
        nlohmann::json{
            {"content", "# Proposal\nFix add(a, b) so tests pass.\n## Non-Goals\n- Do not touch `proposal.md`.\n"},
            {"conflict_demo", true},
        }.dump(),
        "application/json");
    assert(push_res && push_res->status == 200);
    auto pj = nlohmann::json::parse(push_res->body);
    assert(pj["ok"] == true);
    assert(pj["state"]["phase"] == "IntentAudit");

    // 3. Approve plan -> L1 hits conflict & escalates cleanly
    auto approve_res = cli.Post("/api/plan/approve", "{}", "application/json");
    assert(approve_res && approve_res->status == 200);
    auto aj = nlohmann::json::parse(approve_res->body);
    assert(aj["state"]["phase"] == "Escalated");
    assert(aj["state"].contains("escalation"));

    // 4. Escalate to L2 -> updates plan, re-verifies, fixes, passes acceptance command (Completed)
    auto l2_res = cli.Post("/api/escalate/l2", "{}", "application/json");
    assert(l2_res && l2_res->status == 200);
    auto lj = nlohmann::json::parse(l2_res->body);
    assert(lj["state"]["phase"] == "Completed");
    assert(lj["state"]["telemetry"]["exit_code"] == 0);

    // 5. SSE stream tails real JSONL events and exits cleanly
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

    // 6. Rollback restores clean git baseline
    auto rb_res = cli.Post("/api/rollback", "{}", "application/json");
    assert(rb_res && rb_res->status == 200);
    auto rbj = nlohmann::json::parse(rb_res->body);
    assert(rbj["ok"] == true);

    srv.stop();
    remove_dir_force(ws);
    std::cout << "test_http_sse_bridge PASSED\n";
    return 0;
}
