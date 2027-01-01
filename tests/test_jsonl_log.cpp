#include <cassert>
#include <filesystem>
#include <iostream>

#include "thermal/jsonl_log.hpp"

using namespace thermal;

int main() {
    const auto temp_dir = std::filesystem::temp_directory_path() / "thermal_test_jsonl";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);
    const auto log_path = temp_dir / "run-jsonl-01.jsonl";

    {
        JsonlEventLog log(log_path, "run-jsonl-01");
        auto e1 = log.append("intent", "proposal_loaded", PhaseKind::Planning, TierKind::L2,
                             {{"proposal", "proposal.md"}});
        assert(e1.seq == 1);

        log.append("execution", "llm_turn", PhaseKind::Planning, TierKind::L2,
                   {{"tokens_in", 400u}, {"tokens_out", 120u}, {"latency_ms", 310}});
        log.append("intent", "prefilter_rejected", PhaseKind::PreFilterCheck, TierKind::L2,
                   {{"reason", "missing symbol foo"}});
        log.append("execution", "llm_turn", PhaseKind::Planning, TierKind::L2,
                   {{"tokens_in", 500u}, {"tokens_out", 150u}, {"latency_ms", 290}});
        log.append("intent", "intent_audit_approved", PhaseKind::IntentAudit, TierKind::L2,
                   {{"approved", true}});
        log.append("execution", "llm_turn", PhaseKind::ExecutingL1, TierKind::L1,
                   {{"tokens_in", 300u}, {"tokens_out", 80u}, {"latency_ms", 180}});
        log.append("execution", "escalated", PhaseKind::Escalated, TierKind::L1,
                   {{"conflict_point", "missing dependency header"}});
        log.append("execution", "llm_turn", PhaseKind::ExecutingL2, TierKind::L2,
                   {{"tokens_in", 600u}, {"tokens_out", 200u}, {"latency_ms", 420}});
        log.append("execution", "verification_result", PhaseKind::Verifying, TierKind::L2,
                   {{"exit_code", 0}, {"command", "ctest"}});
        log.append("execution", "run_finished", PhaseKind::Completed, TierKind::L2,
                   {{"exit_code", 0}});
    }

    const auto events = JsonlEventLog::read_all(log_path);
    assert(events.size() == 10);
    assert(events.front().seq == 1);
    assert(events.back().seq == 10);

    const auto telemetry = RunTelemetry::derive_from_jsonl(log_path);
    assert(telemetry.run_id == "run-jsonl-01");
    assert(telemetry.event_count == 10);
    assert(telemetry.tokens_in == 1800);
    assert(telemetry.tokens_out == 550);
    assert(telemetry.iterations == 4);
    assert(telemetry.tier == "L2");
    assert(telemetry.rejections == 1);
    assert(telemetry.escalations == 1);
    assert(telemetry.exit_code == 0);
    assert(telemetry.total_latency_ms == 1200);
    assert(telemetry.final_phase == "Completed");
    assert(telemetry.halt_reason.empty());

    // Verify circuit breaker halt reason capture
    const auto halt_log_path = temp_dir / "run-jsonl-02.jsonl";
    {
        JsonlEventLog log(halt_log_path, "run-jsonl-02");
        log.append("execution", "circuit_breaker_halt", PhaseKind::Halted, TierKind::L1,
                   {{"reason", "max_iterations_exceeded"}, {"exit_code", 1}});
    }
    const auto halt_tel = RunTelemetry::derive_from_jsonl(halt_log_path);
    assert(halt_tel.halt_reason == "max_iterations_exceeded");
    assert(halt_tel.final_phase == "Halted");

    std::filesystem::remove_all(temp_dir);
    std::cout << "test_jsonl_log PASSED\n";
    return 0;
}
