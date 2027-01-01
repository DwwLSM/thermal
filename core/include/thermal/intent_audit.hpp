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

class IIntentAuditor {
public:
    virtual ~IIntentAuditor() = default;
    [[nodiscard]] virtual IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) = 0;
};

// Deterministic local auditor checking Non-Goal compliance and intent coverage against proposal.md.
class DeterministicIntentAuditor final : public IIntentAuditor {
public:
    [[nodiscard]] IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) override;
};

// LLM-backed Intent-side semantic auditor (uses L2 endpoint), with deterministic pre-checks.
class LlmIntentAuditor final : public IIntentAuditor {
public:
    LlmIntentAuditor(ILlmClient& client, EndpointConfig endpoint)
        : client_(client), endpoint_(std::move(endpoint)) {}

    [[nodiscard]] IntentAuditResult audit(
        const std::string& proposal_markdown,
        const std::string& plan_markdown,
        const ParsedPlan& parsed_plan) override;

private:
    ILlmClient& client_;
    EndpointConfig endpoint_;
    DeterministicIntentAuditor fallback_;
};

}  // namespace thermal
