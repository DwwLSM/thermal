#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>

#include "thermal/bench.hpp"

using namespace thermal;

int main() {
    const auto runs_dir = std::filesystem::temp_directory_path() / "thermal_test_bench_runs";
    std::filesystem::remove_all(runs_dir);

    const std::filesystem::path suite_path =
        std::filesystem::path(THERMAL_SOURCE_DIR) / "tests" / "bench" / "smoke.json";

    BenchmarkRunner bench(runs_dir);
    const auto report = bench.run_suite(suite_path);

    assert(report.suite_name == "thermal-mvp-smoke");
    assert(report.task_count == 2);
    assert(report.outcomes.size() == 4);

    // L1-only passes the direct task (1/2 = 0.5) and cleanly escalates on the premise conflict
    assert(report.l1_only.tasks_total == 2);
    assert(report.l1_only.tasks_passed == 1);
    assert(std::fabs(report.l1_only.pass_rate - 0.5) < 1e-9);
    assert(report.l1_only.total_escalations == 1);
    assert(report.l1_only.total_tokens_in > 0);
    assert(report.l1_only.total_tokens_out > 0);

    // L1+L2 escalation resolves both tasks (2/2 = 1.0)
    assert(report.l1_l2_escalate.tasks_total == 2);
    assert(report.l1_l2_escalate.tasks_passed == 2);
    assert(std::fabs(report.l1_l2_escalate.pass_rate - 1.0) < 1e-9);
    assert(report.l1_l2_escalate.total_escalations == 1);

    // Every recorded outcome must reference a real persisted JSONL file
    for (const auto& o : report.outcomes) {
        assert(std::filesystem::exists(o.jsonl_log_path));
        assert(o.telemetry.event_count > 0);
    }

    std::filesystem::remove_all(runs_dir);
    std::cout << "test_bench PASSED\n";
    return 0;
}
