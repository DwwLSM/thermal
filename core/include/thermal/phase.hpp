#pragma once

#include <concepts>
#include <string>
#include <string_view>
#include <utility>

#include "thermal/tier.hpp"

namespace thermal {

enum class PhaseKind {
    Idle,
    Planning,
    PreFilterCheck,
    IntentAudit,
    ExecutingL1,
    ExecutingL2,
    Verifying,
    Completed,
    Escalated,
    Halted,
};

constexpr std::string_view to_string(PhaseKind phase) noexcept {
    switch (phase) {
        case PhaseKind::Idle: return "Idle";
        case PhaseKind::Planning: return "Planning";
        case PhaseKind::PreFilterCheck: return "PreFilterCheck";
        case PhaseKind::IntentAudit: return "IntentAudit";
        case PhaseKind::ExecutingL1: return "Executing<L1>";
        case PhaseKind::ExecutingL2: return "Executing<L2>";
        case PhaseKind::Verifying: return "Verifying";
        case PhaseKind::Completed: return "Completed";
        case PhaseKind::Escalated: return "Escalated";
        case PhaseKind::Halted: return "Halted";
    }
    return "Unknown";
}

// Phase tag types.
namespace phase {

struct Idle final {
    static constexpr PhaseKind kind = PhaseKind::Idle;
};

struct Planning final {
    static constexpr PhaseKind kind = PhaseKind::Planning;
};

struct PreFilterCheck final {
    static constexpr PhaseKind kind = PhaseKind::PreFilterCheck;
};

struct IntentAudit final {
    static constexpr PhaseKind kind = PhaseKind::IntentAudit;
};

template <ExecutionTier Tier>
struct Executing final {
    using tier_type = Tier;
    static constexpr PhaseKind kind =
        std::same_as<Tier, TierL1> ? PhaseKind::ExecutingL1 : PhaseKind::ExecutingL2;
};

struct Verifying final {
    static constexpr PhaseKind kind = PhaseKind::Verifying;
};

struct Completed final {
    static constexpr PhaseKind kind = PhaseKind::Completed;
};

struct Escalated final {
    static constexpr PhaseKind kind = PhaseKind::Escalated;
};

struct Halted final {
    static constexpr PhaseKind kind = PhaseKind::Halted;
};

}  // namespace phase

template <typename P>
concept PhaseTag = requires {
    { P::kind } -> std::convertible_to<PhaseKind>;
};

template <typename P>
struct is_executing_phase : std::false_type {};

template <ExecutionTier Tier>
struct is_executing_phase<phase::Executing<Tier>> : std::true_type {};

template <typename P>
concept ExecutingPhase = PhaseTag<P> && is_executing_phase<P>::value;

// Move-only linear phase token. Cannot be copied or fabricated outside authorized transitions.
template <PhaseTag P>
class PhaseToken final {
public:
    using phase_type = P;

    PhaseToken(const PhaseToken&) = delete;
    PhaseToken& operator=(const PhaseToken&) = delete;

    PhaseToken(PhaseToken&& other) noexcept
        : run_id_(std::move(other.run_id_)), active_(std::exchange(other.active_, false)) {}

    PhaseToken& operator=(PhaseToken&& other) noexcept {
        if (this != &other) {
            run_id_ = std::move(other.run_id_);
            active_ = std::exchange(other.active_, false);
        }
        return *this;
    }

    ~PhaseToken() = default;

    [[nodiscard]] const std::string& run_id() const noexcept { return run_id_; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] static constexpr PhaseKind kind() noexcept { return P::kind; }

private:
    friend class StateMachine;

    explicit PhaseToken(std::string run_id) : run_id_(std::move(run_id)), active_(true) {}

    std::string run_id_;
    bool active_{false};
};

// Authorized deterministic phase transitions.
// Idle -> Planning -> PreFilterCheck -> IntentAudit -> Executing<Tier> -> Verifying -> Completed | Escalated | Halted
class StateMachine final {
public:
    [[nodiscard]] static PhaseToken<phase::Idle> create_run(std::string run_id) {
        return PhaseToken<phase::Idle>(std::move(run_id));
    }

    [[nodiscard]] static PhaseToken<phase::Planning> begin_planning(PhaseToken<phase::Idle>&& token) {
        return transition<phase::Planning>(std::move(token));
    }

    // Consumes Planning token via draft_plan and transitions strictly into PreFilterCheck.
    [[nodiscard]] static PhaseToken<phase::PreFilterCheck> submit_draft_plan(
        PhaseToken<phase::Planning>&& token) {
        return transition<phase::PreFilterCheck>(std::move(token));
    }

    [[nodiscard]] static PhaseToken<phase::IntentAudit> pass_prefilter(
        PhaseToken<phase::PreFilterCheck>&& token) {
        return transition<phase::IntentAudit>(std::move(token));
    }

    [[nodiscard]] static PhaseToken<phase::Planning> reject_prefilter(
        PhaseToken<phase::PreFilterCheck>&& token) {
        return transition<phase::Planning>(std::move(token));
    }

    template <ExecutionTier Tier>
    [[nodiscard]] static PhaseToken<phase::Executing<Tier>> approve_intent_audit(
        PhaseToken<phase::IntentAudit>&& token) {
        return transition<phase::Executing<Tier>>(std::move(token));
    }

    [[nodiscard]] static PhaseToken<phase::Planning> reject_intent_audit(
        PhaseToken<phase::IntentAudit>&& token) {
        return transition<phase::Planning>(std::move(token));
    }

    // L2-only plan update resets execution back to PreFilterCheck -> IntentAudit.
    template <ElevatedTier Tier>
    [[nodiscard]] static PhaseToken<phase::PreFilterCheck> submit_updated_plan(
        PhaseToken<phase::Executing<Tier>>&& token) {
        return transition<phase::PreFilterCheck>(std::move(token));
    }

    // L1-only escalation halts L1 mutations and enters Escalated state.
    template <CanEscalateTier Tier>
    [[nodiscard]] static PhaseToken<phase::Escalated> escalate_from_l1(
        PhaseToken<phase::Executing<Tier>>&& token) {
        return transition<phase::Escalated>(std::move(token));
    }

    // Elevate an Escalated run to L2 execution.
    [[nodiscard]] static PhaseToken<phase::Executing<TierL2>> elevate_to_l2(
        PhaseToken<phase::Escalated>&& token) {
        return transition<phase::Executing<TierL2>>(std::move(token));
    }

    template <ExecutionTier Tier>
    [[nodiscard]] static PhaseToken<phase::Verifying> begin_verifying(
        PhaseToken<phase::Executing<Tier>>&& token) {
        return transition<phase::Verifying>(std::move(token));
    }

    [[nodiscard]] static PhaseToken<phase::Completed> mark_completed(
        PhaseToken<phase::Verifying>&& token) {
        return transition<phase::Completed>(std::move(token));
    }

    template <ExecutionTier Tier>
    [[nodiscard]] static PhaseToken<phase::Executing<Tier>> retry_after_verify_failure(
        PhaseToken<phase::Verifying>&& token) {
        return transition<phase::Executing<Tier>>(std::move(token));
    }

    template <PhaseTag CurrentPhase>
    [[nodiscard]] static PhaseToken<phase::Halted> halt(PhaseToken<CurrentPhase>&& token) {
        return transition<phase::Halted>(std::move(token));
    }

private:
    template <PhaseTag NextPhase, PhaseTag CurrentPhase>
    static PhaseToken<NextPhase> transition(PhaseToken<CurrentPhase>&& current) {
        current.active_ = false;
        return PhaseToken<NextPhase>(std::move(current.run_id_));
    }
};

}  // namespace thermal
