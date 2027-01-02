#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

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
#include "thermal/user_settings.hpp"

namespace {

constexpr const char* kThermalVersion = "0.3.0";

void print_usage() {
    std::cout
        << "thermal v" << kThermalVersion << " — Deterministic C++23 Agent Harness & Local Workbench\n"
        << "Usage:\n"
        << "  thermal                        Launch local workbench (127.0.0.1:7788..7798) and open browser\n"
        << "  thermal --no-open              Launch local workbench without opening browser\n"
        << "  thermal --version\n"
        << "  thermal --help\n"
        << "  thermal run --proposal <path> [--config <path>] [--workspace <dir>] [--mock] "
           "[--demo-conflict] [--elevate-on-conflict] [--no-rollback]\n"
        << "  thermal serve [--port <port>] [--no-open] [--open] [--config <path>] [--workspace <dir>] [--mock]\n"
        << "  thermal bench --suite <path>\n";
}

std::filesystem::path get_executable_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (len > 0 && len < std::size(buf)) {
        return std::filesystem::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string buf(size, '\0');
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            return std::filesystem::weakly_canonical(buf).parent_path();
        }
    }
#else
    char buf[4096]{};
    const ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return std::filesystem::current_path();
}

// Resolve shell/dist strictly relative to the thermal.exe binary directory first.
std::filesystem::path resolve_shell_dist_dir() {
    const auto exe_dir = get_executable_dir();
    const std::vector<std::filesystem::path> candidates = {
        exe_dir / "shell" / "dist",
        exe_dir.parent_path() / "shell" / "dist",
        std::filesystem::current_path() / "shell" / "dist",
    };
    std::error_code ec;
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "index.html", ec)) {
            return std::filesystem::weakly_canonical(c, ec);
        }
    }
    return {};
}

void open_url_in_browser(const std::string& url) {
#ifdef _WIN32
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__APPLE__)
    const std::string cmd = "open \"" + url + "\" >/dev/null 2>&1 &";
    (void)std::system(cmd.c_str());
#else
    const std::string cmd = "xdg-open \"" + url + "\" >/dev/null 2>&1 &";
    (void)std::system(cmd.c_str());
#endif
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
    run_git("config core.autocrlf false");
    run_git("config user.name thermal-mock");
    run_git("config user.email thermal-mock@local");
    run_git("add -A");
    run_git("commit -m baseline");

    return ws;
}

int launch_workbench(
    int start_port,
    int end_port,
    bool open_browser,
    const std::filesystem::path& config_path,
    const std::filesystem::path& workspace_override,
    bool force_mock) {
    thermal::RunConfig cfg{};
    if (!config_path.empty()) {
        try {
            cfg = thermal::RunConfig::load_from_file(config_path);
        } catch (const std::exception& ex) {
            std::cerr << "Error loading config: " << ex.what() << '\n';
            return 2;
        }
    }
    if (!workspace_override.empty()) {
        cfg.workspace_root = std::filesystem::weakly_canonical(workspace_override);
    }
    if (force_mock) {
        cfg.mock_mode = true;
    }

    const auto shell_dist = resolve_shell_dist_dir();
    thermal::ThermalHttpServer srv(cfg, shell_dist);

    const int bound = srv.serve_blocking_range(start_port, end_port, [&](int actual_port) {
        const std::string url = "http://127.0.0.1:" + std::to_string(actual_port);
        std::cout << "Thermal v" << kThermalVersion << " listening on " << url << '\n';
        if (!shell_dist.empty()) {
            std::cout << "Web Shell assets: " << shell_dist.generic_string() << '\n';
        }
        std::cout << "User settings: " << thermal::UserSettings::default_config_path().generic_string()
                  << std::endl;
        if (open_browser) {
            open_url_in_browser(url);
        }
    });

    if (bound <= 0) {
        std::cerr << "Error: Unable to bind any port on 127.0.0.1 in range "
                  << start_port << ".." << end_port << '\n';
        return 1;
    }
    return 0;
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
    } else if (std::filesystem::exists(thermal::UserSettings::default_config_path())) {
        cfg = thermal::UserSettings::load().to_run_config(cfg);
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
        for (const auto& entry : std::filesystem::recursive_directory_iterator(temp_mock_ws, ec)) {
            std::filesystem::permissions(
                entry.path(), std::filesystem::perms::owner_write,
                std::filesystem::perm_options::add, ec);
        }
        std::filesystem::remove_all(temp_mock_ws, ec);
    }
    return res.exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    // Zero-friction double-click launch: argc == 1 starts local workbench on 127.0.0.1:7788..7798
    // and opens the default browser.
    if (argc == 1) {
        return launch_workbench(7788, 7798, true, {}, {}, false);
    }

    const std::string cmd = argv[1];
    if (cmd == "--no-open") {
        int port = -1;
        bool force_mock = false;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--port" && i + 1 < argc) {
                port = std::stoi(argv[++i]);
            } else if (arg == "--mock") {
                force_mock = true;
            }
        }
        return launch_workbench(port > 0 ? port : 7788, port > 0 ? port : 7798,
                                false, {}, {}, force_mock);
    }

    if (cmd == "--version" || cmd == "-v") {
        nlohmann::json info{
            {"name", "thermal"},
            {"version", kThermalVersion},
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
        int explicit_port = -1;
        std::filesystem::path config_path;
        std::filesystem::path workspace_override;
        bool open_browser = false;
        bool force_mock = false;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--port" && i + 1 < argc) {
                explicit_port = std::stoi(argv[++i]);
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--workspace" && i + 1 < argc) {
                workspace_override = argv[++i];
            } else if (arg == "--no-open") {
                open_browser = false;
            } else if (arg == "--open") {
                open_browser = true;
            } else if (arg == "--mock") {
                force_mock = true;
            } else if (arg == "--live") {
                force_mock = false;
            }
        }
        return launch_workbench(
            explicit_port > 0 ? explicit_port : 7788,
            explicit_port > 0 ? explicit_port : 7798,
            open_browser,
            config_path,
            workspace_override,
            force_mock);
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

    std::cerr << "Unknown subcommand: " << cmd << '\n';
    print_usage();
    return 2;
}
