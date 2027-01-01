#include "thermal/intent_audit.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace thermal {

namespace {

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

}  // namespace thermal
