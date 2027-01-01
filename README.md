# Thermal (`v0.1.1`)

**Website & 3-Platform Downloads:** https://dwwlsm.github.io/thermal/ · **Releases:** https://github.com/DwwLSM/thermal/releases

**Thermal** (under **UpwardOps**) is a deterministic C++23 coding-agent harness paired with a minimalist TypeScript local Web Workbench (`thermal-shell`). Double-clicking `thermal.exe` launches the local workbench (`127.0.0.1:7788..7798`) and opens the UI automatically—with in-UI OpenAI-compatible settings, connection testing, native workspace folder picking, conversational Intent scoping, compile-time tier/phase invariants, bidirectional `plan.md` verification, Git rollback, and append-only JSONL observability.

## Architecture

- **`thermal-core` (C++23, CMake + Ninja + OpenSSL)**
  - **Compile-Time Safety (`tier.hpp`, `phase.hpp`, `tool_contract.hpp`):** Distinct `TierL1` / `TierL2` tags constrained via C++20 `concepts` and linear move-only `PhaseToken<Phase>` transitions (`Idle -> Planning -> PreFilterCheck -> IntentAudit -> Executing<Tier> -> Verifying -> Completed | Escalated | Halted`). `TierL1` physically omits `update_plan` and allowlist expansion at compile time, and `edit_file` is uncallable outside `Executing<Tier>`.
  - **Minimal Single-Stack Dependencies:** `nlohmann/json` + `cpp-httplib` with `CPPHTTPLIB_OPENSSL_SUPPORT` (`OpenSSL::SSL` / `OpenSSL::Crypto`). No Boost, no WebSocket stack, no AST parsers.
  - **Hard Runtime Gates (`tools.hpp`, `sandbox.hpp`):** SHA-256 read-before-edit observation map, diff-path allowlist, workspace root containment, `proposal.md` write protection, command allowlist + timeout + output cap behind `ISandbox` / `ICommandRunner`.
  - **Bidirectional `plan.md` Verification (`prefilter.hpp`, `intent_audit.hpp`):** Stage 1 deterministic zero-cost C++ pre-filter (required sections, file existence or `new`, word-boundary regex `\b<symbol>\b` symbol checks) + Stage 2 Intent-side semantic audit with `max_plan_rejections` cap (default `3`).
  - **Circuit Breaker, Git Rollback & JSONL Telemetry (`circuit_breaker.hpp`, `git_manager.hpp`, `jsonl_log.hpp`):** Clean Git baseline snapshots, diff artifacts, one-command rollback, and append-only `runs/<run_id>.jsonl` logs from which all telemetry is derived.
- **`thermal-shell` (`shell/`, TypeScript + Vite)**
  - Thin local UI over `thermal serve` (`127.0.0.1` HTTP POST controls + one-way SSE tailing of `runs/<run_id>.jsonl`).
  - Decoupled **Intent** and **Execution** surfaces with single-pane focus, split-view toggle, and collapsible slide-over drawer (`1`/`2`/`3` or `Cmd/Ctrl+K` palette).
  - One primary action per lifecycle phase; secondary actions in `Cmd/Ctrl+K`; tool traces collapsed by default and auto-expanded on rejections, blocks, escalations, or halts.

## Prerequisites

- C++23 compiler (GCC 14+, Clang 17+, or MSVC 2022+)
- CMake 3.24+ and Ninja (optional `ccache`)
- OpenSSL development libraries
- Git and Python 3 (for fixture tests & smoke benchmarks)
- Node.js 20+ and `pnpm` (for `shell/`)

## Build & Test

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Build the minimalist Web Shell:

```bash
cd shell
pnpm install --frozen-lockfile
pnpm typecheck
pnpm build
```

## Quickstart

### 1. Headless Closed-Loop Demo (Offline Mock)

```bash
# Happy path: L2 drafts plan -> PreFilter & IntentAudit pass -> L1 fixes -> exit code 0
./build/thermal run --proposal tests/fixtures/sample_proposal.md --mock

# Conflict interception + L2 elevation demo:
# L1 hits premise mismatch -> plan.md & out-of-allowlist edits blocked -> escalates -> L2 updates plan -> exit code 0
./build/thermal run --proposal tests/fixtures/sample_proposal.md --mock --demo-conflict --elevate-on-conflict
```

### 2. Real OpenAI-Compatible Endpoints

Copy `thermal.example.json` to `thermal.local.json`, configure `l1` and `l2` endpoints (`base_url`, `api_key_env`, `model`, `compat`), export your API keys, and run:

```bash
./build/thermal run --proposal proposal.md --config thermal.local.json
```

### 3. Local Workbench (Zero-Friction Launch)

Double-click `thermal.exe` (or run `./build/thermal` with no arguments):
- Automatically binds the first free port in `127.0.0.1:7788..7798`
- Resolves `shell/dist/` relative to the `thermal.exe` binary directory
- Opens your default browser automatically (pass `--no-open` to stay headless)
- Stores user settings outside your Git repositories in `%LOCALAPPDATA%\Thermal\config.json` (Windows) or `~/.config/thermal/config.json` (Unix)

Inside the UI, click the workspace/model pill (or press `Cmd/Ctrl+K` / `,`) to configure Base URL, API Key, L1/L2 models, run **Test Connection**, and browse for a target Git workspace. Press `1`/`2`/`3` or `Cmd/Ctrl+K` to switch between Single-Pane Focus, Split View, and Slide-Over Drawer.

Headless bridge mode is also available:

```bash
./build/thermal serve --port 7788 --no-open
```

### 4. Paired Benchmark Harness (`L1-only` vs. `L1+L2 Escalation`)

```bash
./build/thermal bench --suite tests/bench/smoke.json
```

All reported pass rates, token counts, rejections, escalations, and halts are derived strictly from recorded `runs/*.jsonl` event logs.

## Explicit Non-Goals (`v0.1.0` MVP)

- No dynamic plugin runtime, DI container, or HMR marketplace.
- No Boost, WebSocket server, duplicate HTTP stacks, or AST/Tree-sitter/libclang parsers in core.
- No OS-level process sandboxing implementation yet (`bwrap`/Seatbelt/Windows ACL stay behind `ISandbox`).
- No multi-agent persona chatter, MCP ecosystems, Electron packaging, or cloud multi-tenancy.
