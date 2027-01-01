#pragma once

#include <string_view>

namespace thermal {

// Ultra-short operational system prompts (<= 8 lines) per plan.md Section 2.2.
inline constexpr std::string_view kL1SystemPrompt =
    "1. In Planning (if configured as planner), inspect the repo and call draft_plan with grounded file/symbol citations.\n"
    "2. In Executing, execute only the approved plan.md within the listed file allowlist.\n"
    "3. Cite observed file paths and command outputs; treat unobserved facts as unverified.\n"
    "4. Never modify plan.md during execution or expand scope.\n"
    "5. On any premise conflict, blocker, or forced workaround, stop immediately and call escalate with observed facts and the exact conflict.\n"
    "6. Report completion only with the exit code 0 output of the acceptance command.";

inline constexpr std::string_view kL2SystemPrompt =
    "1. Operate strictly within proposal.md invariants and Non-Goals.\n"
    "2. In Planning, inspect the repo and call draft_plan; in Executing, follow plan.md.\n"
    "3. If a premise conflict or forced workaround appears, stop patching immediately.\n"
    "4. Diagnose the root cause from observed repo files and command output.\n"
    "5. Call update_plan with grounded file/symbol evidence and wait for re-verification before editing code.\n"
    "6. Report completion only with exit code 0 verification evidence.";

}  // namespace thermal
