#include <cassert>
#include <iostream>

#include "thermal/circuit_breaker.hpp"

using namespace thermal;

int main() {
    // 1. Plan rejection cap (default 3)
    {
        BudgetConfig b{};
        b.max_plan_rejections = 3;
        CircuitBreaker cb(b);
        cb.record_plan_rejection();
        assert(!cb.check().tripped);
        cb.record_plan_rejection();
        assert(!cb.check().tripped);
        cb.record_plan_rejection();
        auto st = cb.check();
        assert(st.tripped);
        assert(st.reason == "max_plan_rejections_exceeded");
    }

    // 2. Iteration cap
    {
        BudgetConfig b{};
        b.max_iterations = 2;
        CircuitBreaker cb(b);
        cb.record_iteration(100, 50);
        assert(!cb.check().tripped);
        cb.record_iteration(100, 50);
        auto st = cb.check();
        assert(st.tripped);
        assert(st.reason == "max_iterations_exceeded");
    }

    // 3. Token cap
    {
        BudgetConfig b{};
        b.max_total_tokens = 500;
        CircuitBreaker cb(b);
        cb.record_iteration(300, 250);
        auto st = cb.check();
        assert(st.tripped);
        assert(st.reason == "max_total_tokens_exceeded");
    }

    // 4. Command timeout loop
    {
        BudgetConfig b{};
        b.max_consecutive_timeouts = 2;
        CircuitBreaker cb(b);
        cb.record_command_timeout();
        assert(!cb.check().tripped);
        cb.reset_command_timeouts();
        cb.record_command_timeout();
        assert(!cb.check().tripped);
        cb.record_command_timeout();
        auto st = cb.check();
        assert(st.tripped);
        assert(st.reason == "command_timeout_loop");
    }

    // 5. Repeated verification failures
    {
        BudgetConfig b{};
        CircuitBreaker cb(b);
        cb.record_verification_failure();
        cb.record_verification_failure();
        assert(!cb.check().tripped);
        cb.record_verification_failure();
        auto st = cb.check();
        assert(st.tripped);
        assert(st.reason == "repeated_verification_failure");
    }

    std::cout << "test_circuit_breaker PASSED\n";
    return 0;
}
