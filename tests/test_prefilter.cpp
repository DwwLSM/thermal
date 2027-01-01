#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "thermal/intent_audit.hpp"
#include "thermal/prefilter.hpp"

using namespace thermal;

namespace {

void write_file(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
}

}  // namespace

int main() {
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_prefilter";
    std::filesystem::remove_all(ws);
    std::filesystem::create_directories(ws);

    write_file(ws / "src" / "math.cpp",
               "int add_numbers(int a, int b) { return a + b; }\n"
               "int multiply(int a, int b) { return a * b; }\n");

    PlanPreFilter pf(ws);

    // 1. Valid plan with existing symbol + explicit (new) file passes
    const std::string valid_plan =
        "## allowlist\n"
        "- src/math.cpp\n"
        "- src/extra.cpp\n\n"
        "## cited_files_and_symbols\n"
        "- src/math.cpp: add_numbers, multiply\n"
        "- src/extra.cpp (new)\n\n"
        "## milestones_or_steps\n"
        "- Update add_numbers and add extra helper\n\n"
        "## acceptance_command\n"
        "ctest --test-dir build --output-on-failure\n";

    auto ok_res = pf.evaluate(valid_plan);
    assert(ok_res.passed);
    assert(ok_res.parsed_plan.allowlist.size() == 2);
    assert(ok_res.parsed_plan.acceptance_command == "ctest --test-dir build --output-on-failure");

    // 2. Word-boundary symbol check MUST reject partial substring ('add' is NOT a word in 'add_numbers')
    const std::string partial_sym_plan =
        "## allowlist\n- src/math.cpp\n\n"
        "## cited_files_and_symbols\n- src/math.cpp: add\n\n"
        "## milestones_or_steps\n- Edit\n\n"
        "## acceptance_command\nctest\n";
    auto partial_res = pf.evaluate(partial_sym_plan);
    assert(!partial_res.passed);

    // 3. Non-existent cited file without (new) fails closed
    const std::string missing_file_plan =
        "## allowlist\n- src/ghost.cpp\n\n"
        "## cited_files_and_symbols\n- src/ghost.cpp: foo\n\n"
        "## milestones_or_steps\n- Edit\n\n"
        "## acceptance_command\nctest\n";
    assert(!pf.evaluate(missing_file_plan).passed);

    // 4. Touching proposal.md or escaping workspace fails closed
    const std::string bad_allow_plan =
        "## allowlist\n- proposal.md\n- ../outside.cpp\n\n"
        "## cited_files_and_symbols\n- src/math.cpp: add_numbers\n\n"
        "## milestones_or_steps\n- Edit\n\n"
        "## acceptance_command\nctest\n";
    auto bad_allow_res = pf.evaluate(bad_allow_plan);
    assert(!bad_allow_res.passed);
    assert(bad_allow_res.errors.size() >= 2);

    // 5. Missing required section fails closed
    const std::string incomplete_plan = "## allowlist\n- src/math.cpp\n";
    assert(!pf.evaluate(incomplete_plan).passed);

    // 6. Stage 2 Deterministic Intent Auditor enforces Non-Goals
    DeterministicIntentAuditor auditor;
    const std::string proposal =
        "# Proposal\nFix math.\n\n## Non-Goals\n- Do not touch `src/forbidden.cpp`.\n";

    auto audit_ok = auditor.audit(proposal, valid_plan, ok_res.parsed_plan);
    assert(audit_ok.approved);

    write_file(ws / "src" / "forbidden.cpp", "int x() { return 0; }\n");
    const std::string nongoal_plan =
        "## allowlist\n- src/forbidden.cpp\n\n"
        "## cited_files_and_symbols\n- src/forbidden.cpp: x\n\n"
        "## milestones_or_steps\n- Modify forbidden file\n\n"
        "## acceptance_command\nctest\n";
    auto pf_ng = pf.evaluate(nongoal_plan);
    assert(pf_ng.passed);
    auto audit_ng = auditor.audit(proposal, nongoal_plan, pf_ng.parsed_plan);
    assert(!audit_ng.approved);

    std::filesystem::remove_all(ws);
    std::cout << "test_prefilter PASSED\n";
    return 0;
}
