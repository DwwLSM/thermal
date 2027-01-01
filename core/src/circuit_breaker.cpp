#include "thermal/circuit_breaker.hpp"

namespace thermal {

nlohmann::json CircuitBreakerStatus::to_json() const {
    return nlohmann::json{
        {"tripped", tripped},
        {"reason", reason},
        {"detail", detail},
        {"iterations", iterations},
        {"plan_rejections", plan_rejections},
        {"consecutive_timeouts", consecutive_timeouts},
        {"consecutive_verify_failures", consecutive_verify_failures},
        {"total_tokens", total_tokens},
        {"elapsed_sec", elapsed_sec},
    };
}

CircuitBreaker::CircuitBreaker(BudgetConfig budgets)
    : budgets_(budgets), started_at_(std::chrono::steady_clock::now()) {}

void CircuitBreaker::record_iteration(std::uint64_t tokens_in, std::uint64_t tokens_out) {
    ++iterations_;
    total_tokens_ += tokens_in + tokens_out;
}

void CircuitBreaker::record_plan_rejection() {
    ++plan_rejections_;
}

void CircuitBreaker::record_command_timeout() {
    ++consecutive_timeouts_;
}

void CircuitBreaker::reset_command_timeouts() {
    consecutive_timeouts_ = 0;
}

void CircuitBreaker::record_verification_failure() {
    ++consecutive_verify_failures_;
}

void CircuitBreaker::reset_verification_failures() {
    consecutive_verify_failures_ = 0;
}

void CircuitBreaker::force_trip(std::string reason, std::string detail) {
    forced_trip_ = true;
    forced_reason_ = std::move(reason);
    forced_detail_ = std::move(detail);
}

CircuitBreakerStatus CircuitBreaker::check() const {
    CircuitBreakerStatus st{};
    st.iterations = iterations_;
    st.plan_rejections = plan_rejections_;
    st.consecutive_timeouts = consecutive_timeouts_;
    st.consecutive_verify_failures = consecutive_verify_failures_;
    st.total_tokens = total_tokens_;
    st.elapsed_sec = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::steady_clock::now() - started_at_)
                         .count();

    if (forced_trip_) {
        st.tripped = true;
        st.reason = forced_reason_;
        st.detail = forced_detail_;
        return st;
    }

    if (budgets_.max_plan_rejections > 0 && plan_rejections_ >= budgets_.max_plan_rejections) {
        st.tripped = true;
        st.reason = "max_plan_rejections_exceeded";
        st.detail = "Plan verification rejected " + std::to_string(plan_rejections_) +
                    " times (cap=" + std::to_string(budgets_.max_plan_rejections) + ")";
        return st;
    }

    if (budgets_.max_iterations > 0 && iterations_ >= budgets_.max_iterations) {
        st.tripped = true;
        st.reason = "max_iterations_exceeded";
        st.detail = "Iteration budget exhausted (" + std::to_string(iterations_) + "/" +
                    std::to_string(budgets_.max_iterations) + ")";
        return st;
    }

    if (budgets_.max_total_tokens > 0 && total_tokens_ >= budgets_.max_total_tokens) {
        st.tripped = true;
        st.reason = "max_total_tokens_exceeded";
        st.detail = "Token budget exhausted (" + std::to_string(total_tokens_) + "/" +
                    std::to_string(budgets_.max_total_tokens) + ")";
        return st;
    }

    if (budgets_.max_wall_time_sec > 0 && st.elapsed_sec >= budgets_.max_wall_time_sec) {
        st.tripped = true;
        st.reason = "wall_time_budget_exceeded";
        st.detail = "Wall time budget exhausted (" + std::to_string(st.elapsed_sec) + "s/" +
                    std::to_string(budgets_.max_wall_time_sec) + "s)";
        return st;
    }

    if (budgets_.max_consecutive_timeouts > 0 &&
        consecutive_timeouts_ >= budgets_.max_consecutive_timeouts) {
        st.tripped = true;
        st.reason = "command_timeout_loop";
        st.detail = "Consecutive command timeouts (" + std::to_string(consecutive_timeouts_) + ")";
        return st;
    }

    if (consecutive_verify_failures_ >= 3) {
        st.tripped = true;
        st.reason = "repeated_verification_failure";
        st.detail = "Acceptance verification failed " +
                    std::to_string(consecutive_verify_failures_) + " consecutive times";
        return st;
    }

    return st;
}

}  // namespace thermal
