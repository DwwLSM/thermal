#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/openai_client.hpp"
#include "thermal/prefilter.hpp"

namespace thermal {

struct IntentAuditResult final {
    bool approved{false};
    std::string summary;
    std::vector<std::string> violations;
    std::uint64_t tokens_in{0};
    std::uint64_t tokens_out{0};
    std::int64_t latency_ms{0};

    nlohmann::json to_json() const;
};

struct GuaranteeCheck final {
    std::string guarantee;
    std::string status{"PASS"};  // "PASS" | "WARN" | "FAIL"
    std::string evidence;

    nlohmann::json to_json() const;
};

struct VerificationCommandEvidence final {
    std::string command;
    int exit_code{0};
    std::string stdout_preview;
    std::string stderr_preview;

    nlohmann::json to_json() const;
};

struct ExecutionEvidenceBundle final {
    std::vector<std::string> changed_files;
    std::string diff_summary;
    std::vector<VerificationCommandEvidence> verification_commands;
    std::string execution_summary;
    std::string tier{"L1"};
};

struct DeliveryReport final {
    std::string verdict{"PASS"};  // "PASS" | "WARN" | "FAIL"
    std::string summary;
    std::vector<GuaranteeCheck> checks;
    std::vector<std::string> changed_files;
    std::vector<VerificationCommandEvidence> verification_commands;
    std::vector<std::string> residual_notes;
    std::string generated_at;
    std::string auditor{"deterministic"};  // "llm" | "deterministic"
    std::uint64_t tokens_in{0};
    std::uint64_t tokens_out{0};
    std::int64_t latency_ms{0};

    nlohmann::json to_json() const;
    static DeliveryReport from_json(const nlohmann::json& j);
};

class IIntentAuditor {
public:
    virtual ~IIntentAuditor() = default;
    [[nodiscard]] virtual IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) = 0;

    [[nodiscard]] virtual DeliveryReport audit_delivery(
        const std::string& proposal_markdown,
        const ExecutionEvidenceBundle& evidence) = 0;
};

// Deterministic local auditor checking Non-Goal compliance and intent coverage against proposal.md.
class DeterministicIntentAuditor final : public IIntentAuditor {
public:
    [[nodiscard]] IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) override;

    [[nodiscard]] DeliveryReport audit_delivery(
        const std::string& proposal_markdown,
        const ExecutionEvidenceBundle& evidence) override;
};

// LLM-backed Intent-side semantic auditor (uses L2/Intent endpoint), with deterministic pre-checks.
class LlmIntentAuditor final : public IIntentAuditor {
public:
    LlmIntentAuditor(ILlmClient& client, EndpointConfig endpoint)
        : client_(client), endpoint_(std::move(endpoint)) {}

    [[nodiscard]] IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) override;

    [[nodiscard]] DeliveryReport audit_delivery(
        const std::string& proposal_markdown,
        const ExecutionEvidenceBundle& evidence) override;

private:
    ILlmClient& client_;
    EndpointConfig endpoint_;
    DeterministicIntentAuditor fallback_;
};

}  // namespace thermal
