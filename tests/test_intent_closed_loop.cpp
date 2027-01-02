#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/http_server.hpp"
#include "thermal/intent_audit.hpp"
#include "thermal/intent_template.hpp"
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
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_intent_closed_loop";
    const auto cfg_dir = std::filesystem::temp_directory_path() / "thermal_test_intent_closed_loop_cfg";
    remove_dir_force(ws);
    remove_dir_force(cfg_dir);
    std::filesystem::create_directories(ws / "src");
    std::filesystem::create_directories(ws / "tests");

    write_file(ws / "src" / "calc.py", "def add(a: int, b: int) -> int:\n    return a - b\n");
    write_file(ws / "tests" / "test_calc.py",
               "import sys\nfrom pathlib import Path\n"
               "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
               "from src.calc import add\n"
               "assert add(2, 3) == 5\n"
               "print('OK')\n");

    git_exec(ws, "init -b main");
    git_exec(ws, "config core.autocrlf false");
    git_exec(ws, "config user.name thermal-closed-loop");
    git_exec(ws, "config user.email thermal-closed-loop@local");
    git_exec(ws, "add -A");
    git_exec(ws, "commit -m baseline");

    // 1. IntentTemplateStore unit checks (.thermal/templates/<slug>.md)
    {
        IntentTemplateStore store(ws);
        const auto builtins = store.list_all();
        assert(builtins.size() >= 2);
        bool saw_php_runtime = false;
        for (const auto& b : builtins) {
            if (b.slug == "php-sqlite-webapp") {
                assert(b.runtime == "php-preview");
                saw_php_runtime = true;
            } else if (b.slug == "bugfix-surgical") {
                assert(b.runtime == "none");
            }
        }
        assert(saw_php_runtime);

        IntentTemplate custom{};
        custom.slug = "api-endpoint-guard";
        custom.title = "Safe API Endpoint";
        custom.description = "Template for REST endpoints with input validation invariants.";
        custom.track = "backend";
        custom.runtime = "php-preview";
        custom.body =
            "# Proposal — {{endpoint_name}}\n\n"
            "## Objective\nAdd `{{endpoint_name}}` returning `{{response_type}}`.\n\n"
            "## Invariants\n- Validate all inputs strictly.\n\n"
            "## Non-Goals\n- Do not modify `proposal.md`.\n\n"
            "## Acceptance\n- `{{test_cmd}}` exits with code 0.\n";

        IntentTemplate saved{};
        std::string err;
        assert(store.save(custom, &saved, &err));
        assert(saved.slug == "api-endpoint-guard");
        assert(saved.params.size() == 3);
        assert(std::filesystem::exists(ws / ".thermal" / "templates" / "api-endpoint-guard.md"));

        const std::string rendered = IntentTemplateStore::render_body(
            saved,
            nlohmann::json{
                {"endpoint_name", "/api/health"},
                {"response_type", "JSON"},
                {"test_cmd", "python tests/test_calc.py"},
            });
        assert(rendered.find("/api/health") != std::string::npos);
        assert(rendered.find("JSON") != std::string::npos);
        assert(rendered.find("{{endpoint_name}}") == std::string::npos);
        assert(store.remove("api-endpoint-guard", &err));
    }

    // 2. Deterministic Post-Execution Delivery Audit checks (PASS vs Non-Goal FAIL)
    {
        DeterministicIntentAuditor auditor;
        const std::string proposal =
            "# Proposal\n\n"
            "## Objective\nFix add() in src/calc.py.\n\n"
            "## Invariants\n- Keep function signature unchanged.\n\n"
            "## Non-Goals\n- Do not touch `secret_module.py` or `proposal.md`.\n";

        ExecutionEvidenceBundle pass_bundle{};
        pass_bundle.changed_files = {"src/calc.py"};
        pass_bundle.verification_commands = {{"python tests/test_calc.py", 0, "OK", ""}};
        const auto pass_rep = auditor.audit_delivery(proposal, pass_bundle);
        assert(pass_rep.verdict == "PASS");
        assert(!pass_rep.checks.empty());

        ExecutionEvidenceBundle fail_bundle = pass_bundle;
        fail_bundle.changed_files.push_back("src/secret_module.py");
        const auto fail_rep = auditor.audit_delivery(proposal, fail_bundle);
        assert(fail_rep.verdict == "FAIL");
    }

    // 3. HTTP Server closed-loop checks (proactive Q&A -> template -> execute -> Delivery Report)
    {
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = ws / "runs";
        cfg.mock_mode = true;

        ThermalHttpServer srv(cfg, {}, cfg_dir / "config.json");
        const int port = srv.start_async(0);
        assert(port > 0);

        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(10, 0);

        // 3a. Proactive clarifying questions on open first turn (does NOT prematurely overwrite proposal)
        auto q_res = cli.Post(
            "/api/intent/chat",
            nlohmann::json{{"message", "Build a calculator feature"}}.dump(),
            "application/json");
        assert(q_res && q_res->status == 200);
        auto qj = nlohmann::json::parse(q_res->body);
        assert(qj["ok"] == true);
        assert(qj["proposal_updated"] == false);
        assert(qj["reply"].get<std::string>().find("1.") != std::string::npos);

        // 3b. Author a reusable template via chat & verify persisted under .thermal/templates/
        auto tc_res = cli.Post(
            "/api/intent/chat",
            nlohmann::json{{"message", "Create a reusable intent template for bugfixes"}}.dump(),
            "application/json");
        assert(tc_res && tc_res->status == 200);
        auto list_res = cli.Get("/api/templates");
        assert(list_res && list_res->status == 200);
        auto lj = nlohmann::json::parse(list_res->body);
        assert(lj["ok"] == true);
        bool found_custom = false;
        for (const auto& t : lj["templates"]) {
            if (t["slug"] == "custom-guarantee-track") found_custom = true;
        }
        assert(found_custom);

        // 3c. Instantiate template with parameters into proposal.md
        auto inst_res = cli.Post(
            "/api/templates/instantiate",
            nlohmann::json{
                {"slug", "custom-guarantee-track"},
                {"values",
                 {{"goal", "Fix add(a, b) sum bug"},
                  {"target_file", "src/calc.py"},
                  {"acceptance_cmd", "python tests/test_calc.py"}}},
            }.dump(),
            "application/json");
        assert(inst_res && inst_res->status == 200);
        auto ij = nlohmann::json::parse(inst_res->body);
        assert(ij["ok"] == true);
        assert(ij["proposal_md"].get<std::string>().find("Fix add(a, b) sum bug") != std::string::npos);

        // 3d. Push proposal -> Approve -> Complete -> Automatic Post-Execution Delivery Report!
        auto push_res = cli.Post(
            "/api/proposal",
            nlohmann::json{{"content", ij["proposal_md"]}, {"mock_mode", true}}.dump(),
            "application/json");
        assert(push_res && push_res->status == 200);

        auto approve_res = cli.Post("/api/plan/approve", "{}", "application/json");
        assert(approve_res && approve_res->status == 200);
        auto aj = nlohmann::json::parse(approve_res->body);
        assert(aj["state"]["phase"] == "Completed");
        assert(aj["state"].contains("delivery_report"));
        assert(aj["state"]["delivery_report"]["verdict"] == "PASS");
        assert(!aj["state"]["delivery_report"]["checks"].empty());

        // Verify SSE / JSONL recorded template + delivery_report events
        std::string sse_body;
        auto sse_res = cli.Get("/api/events?once=1", [&](const char* data, std::size_t len) {
            sse_body.append(data, len);
            return true;
        });
        assert(sse_res && sse_res->status == 200);
        assert(sse_body.find("event: template_saved") != std::string::npos);
        assert(sse_body.find("event: template_instantiated") != std::string::npos);
        assert(sse_body.find("event: delivery_report") != std::string::npos);

        srv.stop();
    }

    remove_dir_force(ws);
    remove_dir_force(cfg_dir);
    std::cout << "test_intent_closed_loop PASSED\n";
    return 0;
}
