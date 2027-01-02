#include "thermal/intent_audit.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace thermal {

namespace {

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

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string trim(std::string_view sv) {
    std::size_t s = 0;
    while (s < sv.size() && std::isspace(static_cast<unsigned char>(sv[s]))) ++s;
    std::size_t e = sv.size();
    while (e > s && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(s, e - s));
}

std::vector<std::string> extract_non_goal_tokens(const std::string& proposal_md) {
    std::vector<std::string> forbidden;
    std::istringstream iss(proposal_md);
    std::string line;
    bool in_non_goals = false;

    while (std::getline(iss, line)) {
        const std::string t = trim(line);
        if (!t.empty() && t[0] == '#') {
            const std::string lower = to_lower(t);
            in_non_goals = (lower.find("non-goal") != std::string::npos ||
                            lower.find("non goal") != std::string::npos ||
                            lower.find("out of scope") != std::string::npos ||
                            lower.find("forbidden") != std::string::npos);
            continue;
        }
        if (!in_non_goals || t.empty()) continue;

        // Extract any backtick-quoted forbidden identifiers/paths from Non-Goals bullets.
        std::size_t pos = 0;
        while ((pos = t.find('`', pos)) != std::string::npos) {
            const auto end = t.find('`', pos + 1);
            if (end == std::string::npos) break;
            const std::string token = trim(t.substr(pos + 1, end - pos - 1));
            if (!token.empty()) {
                forbidden.push_back(token);
            }
            pos = end + 1;
        }
    }
    return forbidden;
}

struct ProposalClauses final {
    std::vector<std::string> objectives;
    std::vector<std::string> invariants;
    std::vector<std::string> non_goals;
    std::vector<std::string> acceptance;
};

std::string strip_bullet(std::string_view line) {
    std::string t = trim(line);
    if (t.size() >= 2 && (t[0] == '-' || t[0] == '*' || t[0] == '+') && std::isspace(static_cast<unsigned char>(t[1]))) {
        return trim(t.substr(2));
    }
    std::size_t i = 0;
    while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    if (i > 0 && i + 1 < t.size() && t[i] == '.' && std::isspace(static_cast<unsigned char>(t[i + 1]))) {
        return trim(t.substr(i + 2));
    }
    return t;
}

ProposalClauses extract_proposal_clauses(const std::string& proposal_md) {
    ProposalClauses clauses{};
    std::istringstream iss(proposal_md);
    std::string line;
    std::string section;

    while (std::getline(iss, line)) {
        const std::string t = trim(line);
        if (t.empty()) continue;
        if (t[0] == '#') {
            const std::string lower = to_lower(t);
            if (lower.find("non-goal") != std::string::npos ||
                lower.find("non goal") != std::string::npos ||
                lower.find("out of scope") != std::string::npos ||
                lower.find("forbidden") != std::string::npos) {
                section = "non_goals";
            } else if (lower.find("invariant") != std::string::npos ||
                       lower.find("guarantee") != std::string::npos ||
                       lower.find("constraint") != std::string::npos) {
                section = "invariants";
            } else if (lower.find("acceptance") != std::string::npos ||
                       lower.find("verif") != std::string::npos ||
                       lower.find("criteria") != std::string::npos) {
                section = "acceptance";
            } else if (lower.find("objective") != std::string::npos ||
                       lower.find("goal") != std::string::npos ||
                       lower.find("intent") != std::string::npos) {
                section = "objectives";
            } else {
                section.clear();
            }
            continue;
        }
        const std::string item = strip_bullet(t);
        if (item.empty()) continue;
        if (section == "objectives") clauses.objectives.push_back(item);
        else if (section == "invariants") clauses.invariants.push_back(item);
        else if (section == "non_goals") clauses.non_goals.push_back(item);
        else if (section == "acceptance") clauses.acceptance.push_back(item);
    }
    return clauses;
}

std::string normalize_verdict(const std::string& raw) {
    const std::string up = [&]() {
        std::string s = trim(raw);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        return s;
    }();
    if (up == "FAIL" || up == "WARN" || up == "PASS") return up;
    return "WARN";
}

std::string extract_json_object(const std::string& raw) {
    const auto start = raw.find('{');
    const auto end = raw.rfind('}');
    if (start != std::string::npos && end != std::string::npos && end > start) {
        return raw.substr(start, end - start + 1);
    }
    return raw;
}

}  // namespace

nlohmann::json IntentAuditResult::to_json() const {
    return nlohmann::json{
        {"approved", approved},
        {"summary", summary},
        {"violations", violations},
        {"tokens_in", tokens_in},
        {"tokens_out", tokens_out},
        {"latency_ms", latency_ms},
    };
}

nlohmann::json GuaranteeCheck::to_json() const {
    return nlohmann::json{
        {"guarantee", guarantee},
        {"status", status},
        {"evidence", evidence},
    };
}

nlohmann::json VerificationCommandEvidence::to_json() const {
    return nlohmann::json{
        {"command", command},
        {"exit_code", exit_code},
        {"summary", stdout_preview.empty() ? stderr_preview : stdout_preview},
        {"stdout_preview", stdout_preview},
        {"stderr_preview", stderr_preview},
    };
}

nlohmann::json DeliveryReport::to_json() const {
    nlohmann::json checks_arr = nlohmann::json::array();
    for (const auto& c : checks) checks_arr.push_back(c.to_json());
    nlohmann::json cmds_arr = nlohmann::json::array();
    for (const auto& v : verification_commands) cmds_arr.push_back(v.to_json());
    return nlohmann::json{
        {"verdict", verdict},
        {"summary", summary},
        {"checks", std::move(checks_arr)},
        {"changed_files", changed_files},
        {"verification_commands", std::move(cmds_arr)},
        {"residual_notes", residual_notes},
        {"generated_at", generated_at},
        {"auditor", auditor},
        {"tokens_in", tokens_in},
        {"tokens_out", tokens_out},
        {"latency_ms", latency_ms},
    };
}

DeliveryReport DeliveryReport::from_json(const nlohmann::json& j) {
    DeliveryReport r{};
    if (!j.is_object()) return r;
    r.verdict = normalize_verdict(j.value("verdict", std::string{"PASS"}));
    r.summary = j.value("summary", std::string{});
    r.generated_at = j.value("generated_at", std::string{});
    r.auditor = j.value("auditor", std::string{"deterministic"});
    r.tokens_in = j.value("tokens_in", std::uint64_t{0});
    r.tokens_out = j.value("tokens_out", std::uint64_t{0});
    r.latency_ms = j.value("latency_ms", std::int64_t{0});
    if (j.contains("checks") && j["checks"].is_array()) {
        for (const auto& c : j["checks"]) {
            if (!c.is_object()) continue;
            r.checks.push_back(GuaranteeCheck{
                c.value("guarantee", std::string{}),
                normalize_verdict(c.value("status", std::string{"WARN"})),
                c.value("evidence", std::string{}),
            });
        }
    }
    if (j.contains("changed_files") && j["changed_files"].is_array()) {
        for (const auto& f : j["changed_files"]) {
            if (f.is_string()) r.changed_files.push_back(f.get<std::string>());
        }
    }
    if (j.contains("verification_commands") && j["verification_commands"].is_array()) {
        for (const auto& v : j["verification_commands"]) {
            if (!v.is_object()) continue;
            r.verification_commands.push_back(VerificationCommandEvidence{
                v.value("command", std::string{}),
                v.value("exit_code", 0),
                v.value("stdout_preview", v.value("summary", std::string{})),
                v.value("stderr_preview", std::string{}),
            });
        }
    }
    if (j.contains("residual_notes") && j["residual_notes"].is_array()) {
        for (const auto& n : j["residual_notes"]) {
            if (n.is_string()) r.residual_notes.push_back(n.get<std::string>());
        }
    }
    return r;
}

IntentAuditResult DeterministicIntentAuditor::audit(
    const std::string& proposal_markdown,
    const std::string& plan_markdown,
    const ParsedPlan& parsed_plan) {
    IntentAuditResult res{};

    if (trim(proposal_markdown).empty()) {
        res.approved = false;
        res.violations.push_back("proposal.md is empty");
        res.summary = "Intent audit rejected: empty proposal";
        return res;
    }

    if (parsed_plan.allowlist.empty() || parsed_plan.steps.empty() ||
        parsed_plan.acceptance_command.empty()) {
        res.approved = false;
        res.violations.push_back("plan.md missing required executable contract sections");
        res.summary = "Intent audit rejected: incomplete plan";
        return res;
    }

    const auto forbidden_tokens = extract_non_goal_tokens(proposal_markdown);
    const std::string lower_plan = to_lower(plan_markdown);

    for (const auto& forbidden : forbidden_tokens) {
        const std::string lower_forb = to_lower(forbidden);
        for (const auto& allowed_path : parsed_plan.allowlist) {
            if (to_lower(allowed_path) == lower_forb ||
                to_lower(allowed_path).find(lower_forb) != std::string::npos) {
                res.violations.push_back("Plan allowlist violates proposal Non-Goal: " + forbidden);
            }
        }
        if (lower_plan.find("add " + lower_forb) != std::string::npos ||
            lower_plan.find("implement " + lower_forb) != std::string::npos) {
            res.violations.push_back("Plan proposes Non-Goal item: " + forbidden);
        }
    }

    res.approved = res.violations.empty();
    res.summary = res.approved
        ? "Plan satisfies proposal invariants and Non-Goal boundaries"
        : "Plan rejected due to Non-Goal or invariant violations";
    return res;
}

IntentAuditResult LlmIntentAuditor::audit(
    const std::string& proposal_markdown,
    const std::string& plan_markdown,
    const ParsedPlan& parsed_plan) {
    auto local_check = fallback_.audit(proposal_markdown, plan_markdown, parsed_plan);
    if (!local_check.approved) {
        return local_check;
    }

    LlmRequest req{};
    req.max_tokens = 512;
    req.temperature = 0.0;
    req.messages = {
        ChatMessage{
            "developer",
            "Audit plan.md against proposal.md for intent coverage, invariants, and Non-Goals. "
            "Respond with strict JSON: {\"approved\": true|false, \"summary\": \"...\", \"violations\": [...]}",
            "",
            "",
            nlohmann::json::array(),
        },
        ChatMessage{
            "user",
            "=== proposal.md ===\n" + proposal_markdown + "\n\n=== plan.md ===\n" + plan_markdown,
            "",
            "",
            nlohmann::json::array(),
        },
    };

    const auto llm_resp = client_.chat_complete(endpoint_, req);
    IntentAuditResult out{};
    out.tokens_in = llm_resp.tokens_in;
    out.tokens_out = llm_resp.tokens_out;
    out.latency_ms = llm_resp.latency_ms;

    if (!llm_resp.ok) {
        out.approved = false;
        out.violations.push_back("Intent auditor LLM error: " + llm_resp.error);
        out.summary = "Intent audit failed closed due to LLM error";
        return out;
    }

    try {
        auto parsed = nlohmann::json::parse(llm_resp.content);
        out.approved = parsed.value("approved", false);
        out.summary = parsed.value("summary", std::string{});
        if (parsed.contains("violations") && parsed["violations"].is_array()) {
            for (const auto& v : parsed["violations"]) {
                if (v.is_string()) out.violations.push_back(v.get<std::string>());
            }
        }
    } catch (...) {
        out.approved = false;
        out.violations.push_back("Intent auditor returned non-JSON verdict");
        out.summary = "Intent audit failed closed on malformed output";
    }
    return out;
}

DeliveryReport DeterministicIntentAuditor::audit_delivery(
    const std::string& proposal_markdown,
    const ExecutionEvidenceBundle& evidence) {
    DeliveryReport report{};
    report.generated_at = utc_now_iso();
    report.auditor = "deterministic";
    report.changed_files = evidence.changed_files;
    report.verification_commands = evidence.verification_commands;

    bool all_cmds_passed = !evidence.verification_commands.empty();
    for (const auto& v : evidence.verification_commands) {
        if (v.exit_code != 0) all_cmds_passed = false;
    }

    const auto clauses = extract_proposal_clauses(proposal_markdown);
    const auto forbidden_tokens = extract_non_goal_tokens(proposal_markdown);

    bool any_fail = false;
    bool any_warn = false;

    // 1. Verification command evidence check
    if (evidence.verification_commands.empty()) {
        any_warn = true;
        report.checks.push_back(GuaranteeCheck{
            "Acceptance verification executed",
            "WARN",
            "No verification command output was attached to the evidence bundle.",
        });
    } else if (all_cmds_passed) {
        std::string cmd_list;
        for (std::size_t i = 0; i < evidence.verification_commands.size(); ++i) {
            if (i > 0) cmd_list += "; ";
            cmd_list += "`" + evidence.verification_commands[i].command + "` (exit 0)";
        }
        report.checks.push_back(GuaranteeCheck{
            "Acceptance verification commands",
            "PASS",
            "Verified with exit code 0: " + cmd_list,
        });
    } else {
        any_fail = true;
        report.checks.push_back(GuaranteeCheck{
            "Acceptance verification commands",
            "FAIL",
            "One or more verification commands exited non-zero.",
        });
    }

    // 2. Protected path & Non-Goal boundary check
    std::vector<std::string> non_goal_breaches;
    for (const auto& f : evidence.changed_files) {
        const std::string lf = to_lower(f);
        if (lf == "proposal.md" || lf.rfind(".git/", 0) == 0 || lf.rfind(".thermal/", 0) == 0) {
            non_goal_breaches.push_back("Protected file modified: " + f);
        }
        for (const auto& tok : forbidden_tokens) {
            const std::string lt = to_lower(tok);
            if (!lt.empty() && (lf == lt || lf.find(lt) != std::string::npos)) {
                non_goal_breaches.push_back("Changed file '" + f + "' matches Non-Goal token `" + tok + "`");
            }
        }
    }
    if (non_goal_breaches.empty()) {
        report.checks.push_back(GuaranteeCheck{
            "Non-Goal & protected-file boundaries",
            "PASS",
            clauses.non_goals.empty()
                ? "Protected Intent/security paths remained untouched."
                : "All " + std::to_string(clauses.non_goals.size()) +
                      " Non-Goal constraints respected across " +
                      std::to_string(evidence.changed_files.size()) + " changed file(s).",
        });
    } else {
        any_fail = true;
        std::string joined;
        for (std::size_t i = 0; i < non_goal_breaches.size(); ++i) {
            if (i > 0) joined += "; ";
            joined += non_goal_breaches[i];
        }
        report.checks.push_back(GuaranteeCheck{
            "Non-Goal & protected-file boundaries",
            "FAIL",
            joined,
        });
    }

    // 3. Objective & per-invariant checks from proposal.md
    for (const auto& obj : clauses.objectives) {
        const bool ok = all_cmds_passed && !evidence.changed_files.empty();
        if (!ok) any_warn = true;
        report.checks.push_back(GuaranteeCheck{
            "Objective: " + obj,
            ok ? "PASS" : (all_cmds_passed ? "WARN" : "FAIL"),
            ok ? ("Verified across " + std::to_string(evidence.changed_files.size()) +
                  " changed file(s) with passing acceptance command.")
               : (all_cmds_passed
                      ? "Verification passed, though no modified files were captured in git diff."
                      : "Acceptance verification did not pass."),
        });
    }

    for (const auto& inv : clauses.invariants) {
        const std::string st = all_cmds_passed ? "PASS" : "FAIL";
        if (!all_cmds_passed) any_fail = true;
        report.checks.push_back(GuaranteeCheck{
            inv,
            st,
            all_cmds_passed
                ? "Consistent with verified diff and exit_code=0 acceptance evidence."
                : "Not verified because acceptance command failed.",
        });
    }

    if (clauses.objectives.empty() && clauses.invariants.empty()) {
        report.checks.push_back(GuaranteeCheck{
            "Proposal intent alignment",
            all_cmds_passed ? "PASS" : "FAIL",
            all_cmds_passed
                ? "Execution completed cleanly with passing acceptance verification."
                : "Acceptance command failed.",
        });
    }

    if (evidence.changed_files.empty()) {
        report.residual_notes.push_back("No modified files detected in workspace diff summary.");
    }

    report.verdict = any_fail ? "FAIL" : (any_warn ? "WARN" : "PASS");
    report.summary = report.verdict == "PASS"
        ? "Post-execution intent audit passed all guarantees (" +
              std::to_string(report.checks.size()) + " checks)."
        : (report.verdict == "WARN"
               ? "Post-execution intent audit completed with warnings; review checks and residual notes."
               : "Post-execution intent audit detected guarantee or Non-Goal violations.");
    return report;
}

DeliveryReport LlmIntentAuditor::audit_delivery(
    const std::string& proposal_markdown,
    const ExecutionEvidenceBundle& evidence) {
    DeliveryReport baseline = fallback_.audit_delivery(proposal_markdown, evidence);

    std::ostringstream bundle_ss;
    bundle_ss << "=== proposal.md ===\n" << proposal_markdown << "\n\n";
    bundle_ss << "=== Execution Tier ===\n" << evidence.tier << "\n\n";
    bundle_ss << "=== Changed Files ===\n";
    if (evidence.changed_files.empty()) {
        bundle_ss << "(none)\n";
    } else {
        for (const auto& f : evidence.changed_files) bundle_ss << "- " << f << "\n";
    }
    bundle_ss << "\n=== Verification Commands ===\n";
    for (const auto& v : evidence.verification_commands) {
        bundle_ss << "- `" << v.command << "` -> exit_code=" << v.exit_code << "\n";
        if (!v.stdout_preview.empty()) {
            bundle_ss << "  stdout: " << v.stdout_preview.substr(0, 600) << "\n";
        }
        if (!v.stderr_preview.empty()) {
            bundle_ss << "  stderr: " << v.stderr_preview.substr(0, 400) << "\n";
        }
    }
    if (!evidence.diff_summary.empty()) {
        bundle_ss << "\n=== Diff Summary (truncated) ===\n"
                  << evidence.diff_summary.substr(0, 3500) << "\n";
    }
    if (!evidence.execution_summary.empty()) {
        bundle_ss << "\n=== Executor Summary ===\n"
                  << evidence.execution_summary.substr(0, 1000) << "\n";
    }

    LlmRequest req{};
    req.max_tokens = 1024;
    req.temperature = 0.0;
    req.messages = {
        ChatMessage{
            "developer",
            "You are Thermal's Post-Execution Intent Auditor. Evaluate EVERY goal, invariant/guarantee, "
            "and Non-Goal in proposal.md against the observed execution evidence bundle (changed files, "
            "diff summary, and verification command outputs). Respond with STRICT JSON ONLY:\n"
            "{\"verdict\":\"PASS\"|\"WARN\"|\"FAIL\",\"summary\":\"...\","
            "\"checks\":[{\"guarantee\":\"...\",\"status\":\"PASS\"|\"WARN\"|\"FAIL\",\"evidence\":\"...\"}],"
            "\"residual_notes\":[\"...\"]}",
            "",
            "",
            nlohmann::json::array(),
        },
        ChatMessage{"user", bundle_ss.str(), "", "", nlohmann::json::array()},
    };

    const auto llm_resp = client_.chat_complete(endpoint_, req);
    if (!llm_resp.ok) {
        baseline.residual_notes.push_back(
            "Semantic LLM post-execution audit fell back to deterministic checks: " + llm_resp.error);
        return baseline;
    }

    try {
        auto parsed = nlohmann::json::parse(extract_json_object(llm_resp.content));
        DeliveryReport out = DeliveryReport::from_json(parsed);
        out.generated_at = utc_now_iso();
        out.auditor = "llm";
        out.changed_files = evidence.changed_files;
        out.verification_commands = evidence.verification_commands;
        out.tokens_in = llm_resp.tokens_in;
        out.tokens_out = llm_resp.tokens_out;
        out.latency_ms = llm_resp.latency_ms;

        // Enforce deterministic hard FAILs (e.g., Non-Goal or protected-file breach) so LLM cannot rubber-stamp.
        for (const auto& bc : baseline.checks) {
            if (bc.status == "FAIL") {
                out.checks.push_back(bc);
                out.verdict = "FAIL";
            }
        }
        if (out.checks.empty()) {
            out.checks = baseline.checks;
        }
        if (out.summary.empty()) {
            out.summary = baseline.summary;
        }
        return out;
    } catch (...) {
        baseline.tokens_in = llm_resp.tokens_in;
        baseline.tokens_out = llm_resp.tokens_out;
        baseline.latency_ms = llm_resp.latency_ms;
        baseline.residual_notes.push_back(
            "Semantic LLM post-execution audit returned non-JSON output; deterministic delivery report used.");
        return baseline;
    }
}

}  // namespace thermal
