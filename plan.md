# `Thermal` MVP Plan (`plan.md`)

- **Project:** `Thermal` (under **UpwardOps**)
- **Repository:** Standalone GitHub repo (`DwwLSM/thermal`)
- **Target Version:** `v0.1.0` (prerelease MVP)
- **Status:** In Execution — v2.2 Final
- **Precedence Contract:** `proposal.md` (Intent) > Observed Code & Command Output (Fact) > `plan.md` (Living Hypothesis)

> **Circuit-Breaker Protocol (Mandatory):**
> If observed code, build output, dependency/link behavior (e.g., OpenSSL on MSVC/MinGW), or tool behavior contradicts `plan.md` or forces a hack/workaround: **STOP editing code immediately**, record the observed conflict, update `plan.md` first, and resume only after re-verification.

## 1. Architectural Blueprint (Decoupled Core & Shell)

`Thermal` separates deterministic execution control from interactive presentation through two strictly decoupled layers:

### 1.1 `thermal-core` (C++20/23)
- **Role:** Deterministic harness engine, compile-time permission & state-machine enforcement, OpenAI-compatible LLM client, atomic tool runner, Git snapshot/rollback manager, verification pre-filter, JSONL event log, and headless CLI / local HTTP + SSE bridge.
- **Compile-Time Safety (Type-State + `concepts`):**
  - **Tier Tokens:** Distinct tag types `TierL1` and `TierL2` constrained via C++20 `concepts`. Tools requiring elevation (`update_plan`) are only callable with `TierL2`; `L1` dispatch tables physically omit `update_plan` and path-allowlist expansion at compile time.
  - **Phase Type-State Machine:** `Idle -> Planning -> PreFilterCheck -> IntentAudit -> Executing<Tier> -> Verifying -> Completed | Escalated | Halted`.
    - `draft_plan` consumes the `Planning` token and transitions strictly into `PreFilterCheck` (Planner tier configurable in config; defaults to `L2` to prevent low-quality initial plan churn, optionally `L1` for benchmarking).
    - Code-mutating tools (`edit_file`) accept only a token issued by `Executing<Tier>`, making pre-verification code writes unrepresentable.
- **Build & Minimal Dependency Profile (CMake + Ninja + ccache):**
  - C++23 target (`CMAKE_CXX_STANDARD 23`, `CMAKE_CXX_STANDARD_REQUIRED ON`, `CMAKE_CXX_EXTENSIONS OFF`) with Ninja generator and optional `ccache` launcher.
  - Strict cross-platform conformance flags: MSVC (`/utf-8`, `/permissive-`, `/Zc:__cplusplus`, `/Zc:preprocessor`, `/W4`, `NOMINMAX`, `WIN32_LEAN_AND_MEAN`); GCC/Clang (`-Wall -Wextra -Wpedantic`).
  - **Single-Stack Minimal Dependencies:** `nlohmann/json` (JSON) + `cpp-httplib` (single lightweight HTTP/HTTPS stack covering both outbound OpenAI-compatible client and local `127.0.0.1` HTTP + SSE server, wired with OpenSSL detection and `CPPHTTPLIB_OPENSSL_SUPPORT` from M0). No Boost, no WebSocket stack, no AST libraries.

### 1.2 `thermal-shell` (Minimalist Local Web UI — TypeScript)
- **Role:** Thin presentation layer over `thermal-core`'s local **HTTP + SSE** interface (one-way SSE tailing of the append-only JSONL event log; HTTP POST for control actions). Zero business logic, zero permission decisions, and zero direct filesystem/LLM access.
- **Protocol-Level Decoupling (Intent vs. Execution):**
  - Two independent logical views & state streams:
    1. **Intent Stream** (`proposal.md` authoring, conversational scoping, and `plan.md` semantic audit).
    2. **Execution Stream** (repo observation, dynamic `plan.md` drafting, L1/L2 execution trace, escalation reports, and final exit-code evidence).
  - **No hardcoded fixed left/right split layout.** The Shell treats Intent and Execution as composable surfaces supporting single-pane focus, split-view toggle, and collapsible slide-over drawers.
- **Minimalist Interaction Discipline (Linear / Arc-Inspired):**
  - Strictly cap visible buttons: each lifecycle phase surfaces **one primary action** (e.g., *Push Proposal*, *Approve Plan*, *Escalate to L2*, *Rollback*); secondary controls live in a `Cmd/Ctrl+K` command palette and keyboard shortcuts.
  - Tool calls, diffs, and command stdout/stderr stay **collapsed by default**, auto-expanding only on user click, verification rejection, escalation, or circuit-breaker halt.

## 2. Core Contracts & Anti-Failure Mechanics

### 2.1 Minimal Atomic Toolset
- `read_file`, `search_repo`, `draft_plan`, `edit_file`, `run_cmd`, `escalate`, `update_plan` with strict schema validation, read-before-edit observation map, diff-path allowlist, command allowlist/timeout, and compile-time tier/phase gating.

### 2.2 Bidirectional `plan.md` Verification Gate
- Stage 1: Deterministic zero-cost C++ pre-filter (required sections, file existence, word-boundary regex symbol check `\b<symbol>\b`, workspace bounds, no `proposal.md` edits).
- Stage 2: Intent-side semantic audit against `proposal.md` with configurable `max_plan_rejections` cap (default `3`).

### 2.3 Circuit Breaker, Git Rollback & Observability
- Git baseline snapshot & clean rollback manager, tiered verification gates ("No Proof, No Done": exit code `0`), append-only JSONL event logs (`runs/<run_id>.jsonl`), and derived real telemetry.

## 3. Milestones
- **M0:** Standalone GitHub repo, C++23 + OpenSSL build, Type-State skeleton & compile-time `static_assert` tests.
- **M1:** OpenAI-compatible client, JSONL event log & atomic tools with hard gates.
- **M2:** Bidirectional verification gate, Git rollback, circuit breaker & headless CLI closed-loop demo.
- **M3:** Local HTTP + SSE bridge (`thermal serve`) & minimalist TypeScript Web Shell (`shell/`).
- **M4:** Paired benchmark harness (`thermal bench`), README, and `v0.1.0` GitHub prerelease.
