#pragma once

#include <concepts>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "thermal/phase.hpp"
#include "thermal/tier.hpp"

namespace thermal {

struct ToolResult final {
    bool ok{false};
    nlohmann::json data{};
    std::string error{};

    static ToolResult success(nlohmann::json payload) {
        return ToolResult{true, std::move(payload), {}};
    }

    static ToolResult failure(std::string message) {
        return ToolResult{false, nlohmann::json::object(), std::move(message)};
    }

    nlohmann::json to_json() const {
        if (ok) {
            return nlohmann::json{{"ok", true}, {"data", data}};
        }
        return nlohmann::json{{"ok", false}, {"error", error}};
    }
};

struct EscalationReport final {
    std::vector<std::string> observed_facts;
    std::string conflict_point;
    std::string blocker;

    nlohmann::json to_json() const {
        return nlohmann::json{
            {"observed_facts", observed_facts},
            {"conflict_point", conflict_point},
            {"blocker", blocker},
        };
    }
};

// Compile-time gated tool dispatch signatures.
// 1. draft_plan: Planning phase ONLY; consumes PhaseToken<Planning> and returns PhaseToken<PreFilterCheck>.
template <typename Handler>
auto invoke_draft_plan(
    PhaseToken<phase::Planning>&& token,
    const nlohmann::json& args,
    Handler&& handler) -> std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> {
    ToolResult res = std::invoke(std::forward<Handler>(handler), args);
    return {std::move(res), StateMachine::submit_draft_plan(std::move(token))};
}

// 2. edit_file: Executing<Tier> ONLY; pre-verification code writes are unrepresentable.
template <ExecutionTier Tier, typename Handler>
auto invoke_edit_file(
    const PhaseToken<phase::Executing<Tier>>& token,
    const nlohmann::json& args,
    Handler&& handler) -> ToolResult {
    (void)token;
    return std::invoke(std::forward<Handler>(handler), args);
}

// 3. update_plan: Executing<TierL2> ONLY; physically uncallable with TierL1 or non-Executing phases.
template <ElevatedTier Tier, typename Handler>
auto invoke_update_plan(
    PhaseToken<phase::Executing<Tier>>&& token,
    const nlohmann::json& args,
    Handler&& handler) -> std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> {
    ToolResult res = std::invoke(std::forward<Handler>(handler), args);
    return {std::move(res), StateMachine::submit_updated_plan(std::move(token))};
}

// 4. escalate: Executing<TierL1> ONLY; halts L1 mutations and enters Escalated phase.
template <CanEscalateTier Tier, typename Handler>
auto invoke_escalate(
    PhaseToken<phase::Executing<Tier>>&& token,
    const nlohmann::json& args,
    Handler&& handler) -> std::pair<ToolResult, PhaseToken<phase::Escalated>> {
    ToolResult res = std::invoke(std::forward<Handler>(handler), args);
    return {std::move(res), StateMachine::escalate_from_l1(std::move(token))};
}

// Tier-specific compile-time dispatch tables:
// TierL1 physically omits update_plan and expand_allowlist members.
template <ExecutionTier Tier>
struct ToolDispatchTable;

template <>
struct ToolDispatchTable<TierL1> final {
    using tier_type = TierL1;
    std::function<ToolResult(const nlohmann::json&)> read_file;
    std::function<ToolResult(const nlohmann::json&)> search_repo;
    std::function<ToolResult(const nlohmann::json&)> edit_file;
    std::function<ToolResult(const nlohmann::json&)> run_cmd;
    std::function<ToolResult(const nlohmann::json&)> escalate;
};

template <>
struct ToolDispatchTable<TierL2> final {
    using tier_type = TierL2;
    std::function<ToolResult(const nlohmann::json&)> read_file;
    std::function<ToolResult(const nlohmann::json&)> search_repo;
    std::function<ToolResult(const nlohmann::json&)> edit_file;
    std::function<ToolResult(const nlohmann::json&)> run_cmd;
    std::function<ToolResult(const nlohmann::json&)> update_plan;
    std::function<ToolResult(const nlohmann::json&)> expand_allowlist;
};

}  // namespace thermal
