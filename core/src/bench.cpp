#include "thermal/bench.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>

#include "thermal/sandbox.hpp"

namespace thermal {

namespace {

void write_text_file(const std::filesystem::path& p, const std::string& content) {
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << content;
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

std::filesystem::path seed_task_repo(const std::string& slug, const BenchTaskSpec& task) {
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const auto ws = std::filesystem::temp_directory_path() /
                    ("thermal_bench_" + slug + "_" + std::to_string(ts));
    remove_dir_force(ws);
    std::filesystem::create_directories(ws / "src");
    std::filesystem::create_directories(ws / "tests");

    write_text_file(ws / "proposal.md", task.proposal_md);

    const bool conflict = (task.scenario == "premise_conflict");
    if (conflict) {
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
                    "print('bench_task_ok')\n");

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    const std::vector<std::string> git_allow = {"git"};
    auto run_git = [&](const std::string& args) {
        CommandRequest req{};
        req.command = "git " + args;
        req.working_dir = ws;
        req.timeout = std::chrono::milliseconds(10000);
        (void)runner.run(req, git_allow);
    };
    run_git("init -b main");
    run_git("config core.autocrlf false");
    run_git("config user.name thermal-bench");
    run_git("config user.email thermal-bench@local");
    run_git("add -A");
    run_git("commit -m baseline");
    return ws;
}

void accumulate_arm(BenchArmSummary& summary, const BenchTaskOutcome& outcome) {
    ++summary.tasks_total;
    if (outcome.final_phase == "Completed" && outcome.exit_code == 0) {
        ++summary.tasks_passed;
    }
    summary.total_tokens_in += outcome.telemetry.tokens_in;
    summary.total_tokens_out += outcome.telemetry.tokens_out;
    summary.total_iterations += outcome.telemetry.iterations;
    summary.total_rejections += outcome.telemetry.rejections;
    summary.total_escalations += outcome.telemetry.escalations;
    if (outcome.final_phase == "Halted" || !outcome.telemetry.halt_reason.empty()) {
        ++summary.total_halts;
    }
    summary.total_latency_ms += outcome.telemetry.total_latency_ms;
    summary.pass_rate = summary.tasks_total > 0
        ? static_cast<double>(summary.tasks_passed) / static_cast<double>(summary.tasks_total)
        : 0.0;
}

}  // namespace

nlohmann::json BenchArmSummary::to_json() const {
    return nlohmann::json{
        {"arm", arm},
        {"tasks_total", tasks_total},
        {"tasks_passed", tasks_passed},
        {"pass_rate", pass_rate},
        {"total_tokens_in", total_tokens_in},
        {"total_tokens_out", total_tokens_out},
        {"total_tokens", total_tokens_in + total_tokens_out},
        {"total_iterations", total_iterations},
        {"total_rejections", total_rejections},
        {"total_escalations", total_escalations},
        {"total_halts", total_halts},
        {"total_latency_ms", total_latency_ms},
    };
}

nlohmann::json BenchTaskOutcome::to_json() const {
    return nlohmann::json{
        {"task_id", task_id},
        {"arm", arm},
        {"final_phase", final_phase},
        {"exit_code", exit_code},
        {"jsonl_log_path", jsonl_log_path},
        {"telemetry", telemetry.to_json()},
    };
}

nlohmann::json BenchSuiteReport::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& o : outcomes) {
        arr.push_back(o.to_json());
    }
    return nlohmann::json{
        {"suite_name", suite_name},
        {"task_count", task_count},
        {"comparison",
         {
             {"l1_only", l1_only.to_json()},
             {"l1_l2_escalate", l1_l2_escalate.to_json()},
         }},
        {"outcomes", std::move(arr)},
    };
}

BenchmarkRunner::BenchmarkRunner(std::filesystem::path runs_dir)
    : runs_dir_(std::move(runs_dir)) {}

std::pair<std::string, std::vector<BenchTaskSpec>> BenchmarkRunner::load_suite(
    const std::filesystem::path& suite_path) {
    std::ifstream in(suite_path);
    if (!in.is_open()) {
        throw std::runtime_error("Unable to open benchmark suite: " + suite_path.string());
    }
    nlohmann::json parsed;
    in >> parsed;
    if (!parsed.is_object() || !parsed.contains("tasks") || !parsed["tasks"].is_array()) {
        throw std::invalid_argument("Benchmark suite JSON must contain a 'tasks' array");
    }

    const std::string suite_name = parsed.value("name", suite_path.stem().string());
    std::vector<BenchTaskSpec> tasks;
    for (const auto& t : parsed["tasks"]) {
        BenchTaskSpec spec{};
        spec.id = t.value("id", std::string{});
        spec.title = t.value("title", spec.id);
        spec.scenario = t.value("scenario", std::string{"happy_path"});
        spec.proposal_md = t.value("proposal_md", std::string{});
        if (spec.id.empty() || spec.proposal_md.empty()) {
            throw std::invalid_argument("Each benchmark task requires non-empty 'id' and 'proposal_md'");
        }
        tasks.push_back(std::move(spec));
    }
    return {suite_name, std::move(tasks)};
}

BenchSuiteReport BenchmarkRunner::run_suite(const std::filesystem::path& suite_path) const {
    const auto [suite_name, tasks] = load_suite(suite_path);
    BenchSuiteReport report{};
    report.suite_name = suite_name;
    report.task_count = static_cast<int>(tasks.size());
    report.l1_only.arm = "l1_only";
    report.l1_l2_escalate.arm = "l1_l2_escalate";

    const std::filesystem::path resolved_runs = std::filesystem::absolute(runs_dir_);
    std::filesystem::create_directories(resolved_runs);

    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);

    auto run_single_arm = [&](const BenchTaskSpec& task, const std::string& arm, bool elevate_l2) {
        const auto ws = seed_task_repo(task.id + "_" + arm, task);
        RunConfig cfg{};
        cfg.workspace_root = ws;
        cfg.runs_dir = resolved_runs;
        cfg.mock_mode = true;

        MockScenario scenario = MockScenario::HappyPath;
        if (task.scenario == "premise_conflict") {
            scenario = elevate_l2 ? MockScenario::ConflictElevateToL2
                                  : MockScenario::ConflictEscalateOnly;
        }

        auto mock_client = HarnessEngine::make_mock_client(scenario);
        HarnessEngine engine(cfg, *mock_client, runner);

        const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
        HarnessRunOptions opts{};
        opts.run_id = "bench-" + task.id + "-" + arm + "-" + std::to_string(ts);
        opts.proposal_path = ws / "proposal.md";
        opts.mock_mode = true;
        opts.mock_scenario = scenario;
        opts.auto_elevate_to_l2 = elevate_l2;
        opts.rollback_on_halt = true;

        const auto res = engine.run(opts);

        // Derive telemetry strictly from the persisted JSONL file on disk (zero placeholder metrics).
        BenchTaskOutcome outcome{};
        outcome.task_id = task.id;
        outcome.arm = arm;
        outcome.final_phase = std::string(to_string(res.final_phase));
        outcome.exit_code = res.exit_code;
        outcome.jsonl_log_path = res.jsonl_log_path.generic_string();
        outcome.telemetry = RunTelemetry::derive_from_jsonl(res.jsonl_log_path);

        remove_dir_force(ws);
        return outcome;
    };

    for (const auto& task : tasks) {
        auto out_l1 = run_single_arm(task, "l1_only", false);
        accumulate_arm(report.l1_only, out_l1);
        report.outcomes.push_back(std::move(out_l1));

        auto out_l1_l2 = run_single_arm(task, "l1_l2_escalate", true);
        accumulate_arm(report.l1_l2_escalate, out_l1_l2);
        report.outcomes.push_back(std::move(out_l1_l2));
    }

    return report;
}

}  // namespace thermal
