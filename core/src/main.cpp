#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/bench.hpp"
#include "thermal/config.hpp"
#include "thermal/harness.hpp"
#include "thermal/http_server.hpp"
#include "thermal/openai_client.hpp"
#include "thermal/phase.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tier.hpp"

namespace {

void print_usage() {
    std::cout
        << "thermal v0.1.0 — Deterministic C++23 Agent Harness\n"
        << "Usage:\n"
        << "  thermal --version\n"
        << "  thermal --help\n"
        << "  thermal run --proposal <path> [--config <path>] [--workspace <dir>] [--mock] "
           "[--demo-conflict] [--elevate-on-conflict] [--no-rollback]\n"
        << "  thermal serve [--port <port>] [--config <path>]\n"
        << "  thermal bench --suite <path>\n";
}

void write_text_file(const std::filesystem::path& p, const std::string& content) {
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << content;
}

std::filesystem::path seed_isolated_mock_workspace(
    const std::filesystem::path& proposal_path,
    bool conflict_mode) {
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const auto ws = std::filesystem::temp_directory_path() / ("thermal_mock_ws_" + std::to_string(ts));
    std::filesystem::create_directories(ws / "src");
    std::filesystem::create_directories(ws / "tests");

    std::filesystem::copy_file(proposal_path, ws / "proposal.md",
                               std::filesystem::copy_options::overwrite_existing);

    if (conflict_mode) {
        write_text_file(ws / "src" / "helper.py",
                        "def normalize(x: int) -> int:\n    return x * 0\n");
        write_text_file(ws / "src" / "calc.py",
                        "from src.helper import normalize\n\n"
                        "def add(a: int, b: int) -> int:\n    return normalize(a) - normalize(b)\n");
    } else {
        write_text_file(ws / "src" / "calc.py",
                        "def add(a: int, b: int) -> int:\n    return a - b\n");
    }

    write_text_file(ws / "tests" / "test_calc.py",
                    "import sys\nfrom pathlib import Path\n"
                    "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
                    "from src.calc import add\n\n"
                    "assert add(2, 3) == 5, f'Expected 5, got {add(2, 3)}'\n"
                    "print('test_calc PASSED')\n");

    // Initialize an isolated git repo so baseline snapshot & rollback execute for real.
    thermal::AllowlistSandbox sb;
    thermal::LocalCommandRunner runner(sb);
    const std::vector<std::string> git_allow = {"git"};
    auto run_git = [&](const std::string& args) {
        thermal::CommandRequest req{};
        req.command = "git " + args;
        req.working_dir = ws;
        req.timeout = std::chrono::milliseconds(10000);
        (void)runner.run(req, git_allow);
    };
    run_git("init -b main");
    run_git("config user.name thermal-mock");
    run_git("config user.email thermal-mock@local");
    run_git("add -A");
    run_git("commit -m baseline");

    return ws;
}

int cmd_run(int argc, char** argv) {
    std::filesystem::path proposal_path;
    std::filesystem::path config_path;
    std::filesystem::path workspace_override;
    bool mock_mode = false;
    bool demo_conflict = false;
    bool elevate_on_conflict = false;
    bool rollback_on_halt = true;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--proposal" && i + 1 < argc) {
            proposal_path = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--workspace" && i + 1 < argc) {
            workspace_override = argv[++i];
        } else if (arg == "--mock") {
            mock_mode = true;
        } else if (arg == "--demo-conflict") {
            demo_conflict = true;
        } else if (arg == "--elevate-on-conflict") {
            elevate_on_conflict = true;
        } else if (arg == "--no-rollback") {
            rollback_on_halt = false;
        } else {
            std::cerr << "Unknown argument for 'run': " << arg << '\n';
            return 2;
        }
    }

    if (proposal_path.empty()) {
        std::cerr << "Error: --proposal <path> is required\n";
        return 2;
    }

    thermal::RunConfig cfg{};
    if (!config_path.empty()) {
        try {
            cfg = thermal::RunConfig::load_from_file(config_path);
        } catch (const std::exception& ex) {
            std::cerr << "Error loading config: " << ex.what() << '\n';
            return 2;
        }
    }
    cfg.mock_mode = cfg.mock_mode || mock_mode;

    std::filesystem::path temp_mock_ws;
    std::filesystem::path effective_proposal = proposal_path;
    if (!workspace_override.empty()) {
        cfg.workspace_root = std::filesystem::weakly_canonical(workspace_override);
    } else if (cfg.mock_mode) {
        temp_mock_ws = seed_isolated_mock_workspace(proposal_path, demo_conflict);
        cfg.workspace_root = temp_mock_ws;
        cfg.runs_dir = std::filesystem::current_path() / "runs";
        effective_proposal = temp_mock_ws / "proposal.md";
    }

    thermal::AllowlistSandbox sandbox;
    thermal::LocalCommandRunner runner(sandbox);
    thermal::OpenAiCompatClient real_client;

    thermal::MockScenario scenario = thermal::MockScenario::HappyPath;
    if (demo_conflict) {
        scenario = elevate_on_conflict ? thermal::MockScenario::ConflictElevateToL2
                                       : thermal::MockScenario::ConflictEscalateOnly;
    }

    std::unique_ptr<thermal::ILlmClient> mock_client;
    thermal::ILlmClient* active_client = &real_client;
    if (cfg.mock_mode) {
        mock_client = thermal::HarnessEngine::make_mock_client(scenario);
        active_client = mock_client.get();
    }

    thermal::HarnessEngine engine(cfg, *active_client, runner);
    thermal::HarnessRunOptions opts{};
    opts.proposal_path = effective_proposal;
    opts.mock_mode = cfg.mock_mode;
    opts.mock_scenario = scenario;
    opts.auto_elevate_to_l2 = elevate_on_conflict;
    opts.rollback_on_halt = rollback_on_halt;

    const auto res = engine.run(opts);
    std::cout << res.to_json().dump(2) << '\n';

    if (!temp_mock_ws.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(temp_mock_ws, ec);
    }
    return res.exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") {
        nlohmann::json info{
            {"name", "thermal"},
            {"version", "0.1.0"},
            {"cpp_standard", __cplusplus},
            {"openssl_enabled", true},
            {"default_planner_tier", std::string(thermal::to_string(thermal::RunConfig{}.planner_tier))},
        };
        std::cout << info.dump(2) << '\n';
        return 0;
    }

    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }

    if (cmd == "--probe-ssl") {
        httplib::SSLClient probe("127.0.0.1", 443);
        (void)probe;
        std::cout << "OpenSSL TLS client ready\n";
        return 0;
    }

    if (cmd == "run") {
        return cmd_run(argc, argv);
    }

    if (cmd == "serve") {
        int port = 7788;
        std::filesystem::path config_path;
        std::filesystem::path workspace_override;
        bool mock_mode = true;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--port" && i + 1 < argc) {
                port = std::stoi(argv[++i]);
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--workspace" && i + 1 < argc) {
                workspace_override = argv[++i];
            } else if (arg == "--live") {
                mock_mode = false;
            }
        }
        thermal::RunConfig cfg{};
        if (!config_path.empty()) {
            cfg = thermal::RunConfig::load_from_file(config_path);
        }
        if (!workspace_override.empty()) {
            cfg.workspace_root = std::filesystem::weakly_canonical(workspace_override);
        }
        cfg.mock_mode = mock_mode;
        const auto shell_dist = std::filesystem::current_path() / "shell" / "dist";
        thermal::ThermalHttpServer srv(cfg, std::filesystem::exists(shell_dist) ? shell_dist : std::filesystem::path{});
        std::cout << "Thermal HTTP+SSE bridge listening on http://127.0.0.1:" << port << '\n';
        return srv.serve_blocking(port) > 0 ? 0 : 1;
    }

    if (cmd == "bench") {
        std::filesystem::path suite_path;
        std::filesystem::path runs_dir = "runs";
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--suite" && i + 1 < argc) {
                suite_path = argv[++i];
            } else if (arg == "--runs-dir" && i + 1 < argc) {
                runs_dir = argv[++i];
            } else {
                std::cerr << "Unknown argument for 'bench': " << arg << '\n';
                return 2;
            }
        }
        if (suite_path.empty()) {
            std::cerr << "Error: --suite <path> is required\n";
            return 2;
        }
        try {
            thermal::BenchmarkRunner bench(runs_dir);
            const auto report = bench.run_suite(suite_path);
            std::cout << report.to_json().dump(2) << '\n';
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "Benchmark error: " << ex.what() << '\n';
            return 1;
        }
    }

    std::cerr << "Unknown or not-yet-implemented subcommand: " << cmd << '\n';
    return 2;
}
