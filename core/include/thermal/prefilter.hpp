#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace thermal {

struct CitedReference final {
    std::string path;
    bool is_new{false};
    std::vector<std::string> symbols;
};

struct ParsedPlan final {
    std::vector<std::string> allowlist;
    std::vector<CitedReference> citations;
    std::vector<std::string> steps;
    std::string acceptance_command;
};

struct PreFilterResult final {
    bool passed{false};
    ParsedPlan parsed_plan{};
    std::vector<std::string> errors;

    nlohmann::json to_json() const;
};

// Stage 1 — Local Deterministic Pre-Filter (Zero-Cost in C++ Core).
// Verifies required sections, real file existence (or explicit `new`),
// lightweight word-boundary regex symbol existence (`\b<symbol>\b`),
// workspace containment, and protection of `proposal.md`.
class PlanPreFilter final {
public:
    explicit PlanPreFilter(std::filesystem::path workspace_root);

    [[nodiscard]] ParsedPlan parse(const std::string& plan_markdown) const;
    [[nodiscard]] PreFilterResult evaluate(const std::string& plan_markdown) const;

private:
    std::filesystem::path workspace_root_;
};

}  // namespace thermal
