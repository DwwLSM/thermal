#pragma once

#include <concepts>
#include <string_view>

namespace thermal {

enum class TierKind {
    L1,
    L2,
};

constexpr std::string_view to_string(TierKind kind) noexcept {
    switch (kind) {
        case TierKind::L1: return "L1";
        case TierKind::L2: return "L2";
    }
    return "unknown";
}

// Distinct compile-time tier tag types.
struct TierL1 final {
    static constexpr TierKind kind = TierKind::L1;
    static constexpr std::string_view name = "L1";
    static constexpr bool can_update_plan = false;
    static constexpr bool can_expand_allowlist = false;
    static constexpr bool can_escalate = true;
};

struct TierL2 final {
    static constexpr TierKind kind = TierKind::L2;
    static constexpr std::string_view name = "L2";
    static constexpr bool can_update_plan = true;
    static constexpr bool can_expand_allowlist = true;
    static constexpr bool can_escalate = false;
};

// C++20 concepts enforcing tier capabilities at compile time.
template <typename T>
concept ExecutionTier = std::same_as<T, TierL1> || std::same_as<T, TierL2>;

template <typename T>
concept ElevatedTier = ExecutionTier<T> && std::same_as<T, TierL2> && T::can_update_plan;

template <typename T>
concept CanExpandAllowlist = ExecutionTier<T> && T::can_expand_allowlist;

template <typename T>
concept CanEscalateTier = ExecutionTier<T> && std::same_as<T, TierL1> && T::can_escalate;

}  // namespace thermal
