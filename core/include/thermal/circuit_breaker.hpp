#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

#include "thermal/config.hpp"

namespace thermal {

struct CircuitBreakerStatus final {
    bool tripped{false};
    std::string reason;
    std::string detail;
    int iterations{0};
    int plan_rejections{0};
    int consecutive_timeouts{0};
    int consecutive_verify_failures{0};
    std::uint64_t total_tokens{0};
    std::int64_t elapsed_sec{0};

    nlohmann::json to_json() const;
};

class CircuitBreaker final {
public:
    explicit CircuitBreaker(BudgetConfig budgets);

    void record_iteration(std::uint64_t tokens_in, std::uint64_t tokens_out);
    void record_plan_rejection();
    void record_command_timeout();
    void reset_command_timeouts();
    void record_verification_failure();
    void reset_verification_failures();
    void force_trip(std::string reason, std::string detail);

    [[nodiscard]] CircuitBreakerStatus check() const;

private:
    BudgetConfig budgets_;
    std::chrono::steady_clock::time_point started_at_;
    int iterations_{0};
    int plan_rejections_{0};
    int consecutive_timeouts_{0};
    int consecutive_verify_failures_{0};
    std::uint64_t total_tokens_{0};
    bool forced_trip_{false};
    std::string forced_reason_;
    std::string forced_detail_;
};

}  // namespace thermal
