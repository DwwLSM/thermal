# `Thermal` Plan (`plan.md`)

- **Project:** `Thermal` (under **UpwardOps**)
- **Repository:** Standalone GitHub repo (`DwwLSM/thermal`)
- **Current Branch Baseline:** `dev` (`62dc6d2`, ahead of `main` `7b13dfc`)
- **Active Development Target:** `v0.3.0` prerelease candidate (OS Sandbox Hardening & First-Class Secret Vault; also tracked alongside `v0.1.2` / `v0.2.0+` web workbench progression on `dev`)
- **Branch Discipline:** Develop and push verified work strictly to `dev`; do **not** merge to `main` or cut release tags until explicitly tested and approved.
- **Precedence Contract:** `proposal.md` (Intent) > Observed Code & Command Output (Fact) > `plan.md` (Living Hypothesis)

> **Circuit-Breaker Protocol (Mandatory):**
> If observed code, build output, dependency/link behavior (e.g., OpenSSL on MSVC/MinGW), or tool behavior contradicts `plan.md` or forces a hack/workaround: **STOP editing code immediately**, record the observed conflict in [docs/engineering-log.md](docs/engineering-log.md), update `plan.md` first, and resume only after re-verification.

## 1. Architectural Blueprint (Decoupled Core & Shell)

`Thermal` separates deterministic execution control from interactive presentation through two strictly decoupled layers:

### 1.1 `thermal-core` (C++23)
- **Role:** Deterministic harness engine, compile-time permission & state-machine enforcement, OpenAI-compatible streaming LLM client, atomic tool runner, OS-aware sandbox & policy engine, local Secret Vault & post-execute redactor, Git snapshot/rollback manager, verification pre-filter, append-only JSONL event log, and headless CLI / local `127.0.0.1` HTTP + SSE bridge.
- **Compile-Time Safety (Type-State + `concepts`):**
  - **Tier Tokens:** Distinct tag types `TierL1` and `TierL2` constrained via C++20 `concepts`. `update_plan` and allowlist expansion require `TierL2`; `L1` dispatch tables physically omit them at compile time.
  - **Phase Type-State Machine:** `Idle -> Planning -> PreFilterCheck -> IntentAudit -> Executing<Tier> -> Verifying -> Completed | Escalated | Halted`.
- **Single-Stack Minimal Dependencies:** `nlohmann/json` + `cpp-httplib` + `OpenSSL` (`CPPHTTPLIB_OPENSSL_SUPPORT`). C++23 (`-Wall -Wextra -Wpedantic` / MSVC `/W4`), Ninja, optional `ccache`. No Boost, no WebSocket server, no AST libraries.

### 1.2 `thermal-shell` (Minimalist Local & Online Web Workbench — TypeScript)
- **Role:** Thin presentation layer modeled after DeepSeek Harness (`dsh`) while preserving Thermal's Intent ↔ Execution separation and L1/L2 hard gates.
- **Backend Adapter (`ThermalBackend`):**
  - **Desktop (`HttpBackend`):** Connects to local `thermal-core` over `127.0.0.1` HTTP + SSE. Desktop `shell/dist/` MUST stay strictly free of trial/WebGPU/browser-vault code (`@mlc-ai/web-llm`, `@upwardops/thermal-q4`, `BrowserSecretVault`).
  - **Online `/try/` (`WebWorkbenchBackend` / `BrowserTrialBackend`):** Deployed to GitHub Pages (`https://dwwlsm.github.io/thermal/try/`), supporting built-in **Browser WebGPU (`Qwen3.5-4B-q4f16_1-MLC`)**, built-in **`@upwardops/thermal-q4` (`Qwen4-35B-A3B`)**, unrestricted external OpenAI-compatible providers, local folder access (`showDirectoryPicker`), IndexedDB sessions, IndexedDB Web Crypto Secret Vault, and optional **Connect Local Engine (`http://127.0.0.1:7788`)**.
- **Composable Layout:** Collapsible left sidebar (Workspaces, Sessions, Keys, Settings), full-viewport chat-first stage (Single-Pane / Split / Slide-Over Drawer toggle, inline Markdown + unified diff + collapsible tool cards), right collapsible Inspector drawer (`Files`, `Docs`, `Trajectory`), `Cmd/Ctrl+K` palette, and honest topbar Sandbox Status Badge.

## 2. Core Security, Sandbox & Secret Vault Contracts

### 2.1 Deterministic Policy Engine & OS Isolation Seam (`core/include/thermal/sandbox.hpp`, `core/src/sandbox.cpp`)
- **Policy Precedence:** `Deny > Ask > Allow`, fail-closed by default. Unattended / headless `Ask` decisions auto-deny.
- **Execution Modes:** `read-only` (blocks file writes & mutating commands), `workspace-write` (default; network commands require approval), `danger-full-access` (explicit opt-in only).
- **Strict Mode:** Hard-blocks command execution whenever probed OS isolation reports `IsolationLevel::None`.
- **Honest OS Isolation Reporting (`full` | `partial` | `none`):**
  - **Linux:** `bwrap` (mount + `--unshare-net` + `--die-with-parent`) + Landlock probe → `full` (`linux-bwrap` / `linux-bwrap+landlock`), else `partial` (`linux-landlock+pgid` / `linux-pgid`).
  - **macOS:** `/usr/bin/sandbox-exec` Seatbelt profile → `full` (`macos-seatbelt`), else `partial` (`macos-pgid`).
  - **Windows:** Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) + `CreateRestrictedToken(DISABLE_MAX_PRIVILEGE)` + direct `CreateProcessW` argv + scrubbed env → `partial` (`windows-job+restricted-token`; honestly reports no kernel FS/network namespace).
  - **Browser `/try/`:** Sandboxed Web Worker + VFS/FileSystemAccess isolation → `partial` (`browser-web-worker`).
- **Process-Tree, Shell & Path Hardening:**
  - Direct `argv` spawning (`CreateProcessW` / `execve`) blocking unquoted shell chaining/redirection (`; | & > <`), subshells (`` ` ``, `$(`, `${`), and Windows bypasses (`%VAR%`, `^`).
  - Zero-orphan grandchild teardown via Win32 Job Objects / POSIX `setpgid` + `kill(-pid, SIGKILL)`.
  - Host env scrubbed to minimal OS baseline + explicitly authorized session secrets.
  - Anti-self-escalation path guards block writes & plan allowlists targeting `.git/hooks`, `.git/*`, `.thermal/*`, `proposal.md`, and host config/credential directories.

### 2.2 First-Class Secret Vault, Blind Injection & Post-Execute Redaction
- **Storage (Never in Workspace or Git):**
  - **Desktop (`core/src/secret_vault.cpp`):** OS-native credential store (Windows Credential Manager / macOS Keychain) with OpenSSL AES-256-GCM encrypted file vault (`vault.enc` + `0600` key) on Linux and isolated test directories (`THERMAL_CONFIG_DIR` / `THERMAL_VAULT_DIR`).
  - **Browser `/try/` (`shell/src/trial/secret_vault.ts`):** `IndexedDB` encrypted via Web Crypto `AES-GCM-256` with a **non-extractable** `CryptoKey` (survives reloads without passphrase prompt) + optional **Session-only** toggle for shared machines. Never written to `vfs.ts`, `zip.ts`, or preview `<iframe>`s.
- **Blind Injection & Redaction:**
  - LLM prompts receive secret **names** only (`Available secrets: HF_TOKEN, ...`), never values.
  - Enabled secret values are injected only into scrubbed child-process / worker environments at execution time.
  - Deterministic post-execute redactor scrubs plaintext, URL-encoded, Base64, and Base64URL forms as `[REDACTED:<NAME>]` across tool `stdout`/`stderr`, errors, verification results, and `JsonlEventLog` entries.
- **UI Ergonomics:** Prominent **Keys** entry (sidebar, topbar, `/keys`, `Ctrl+K`) + **Chat-Composer Paste Guard** (`shell/src/secret_patterns.ts`) offering one-click move to Keys and `$KEY_NAME` replacement before sending.

## 3. Milestone Status

- **M0–M4 (`v0.1.0` — `main`):** Core C++23 Type-State engine, OpenAI client, JSONL log, atomic tools, PreFilter/IntentAudit, Git rollback, CLI, HTTP+SSE bridge, benchmark harness. — **Complete**
- **`v0.1.1` (`main`):** Zero-friction double-click workbench launch, OS user settings, live connection test, workspace picker, 3-platform CI release workflow, GitHub Pages site (`site/`). — **Complete**
- **`v0.2.0` (`main` `e5d4c46` .. `7b13dfc`):** `dsh`-class dark workbench UI, multi-provider settings, persisted multi-session history, workspace tree/file/git APIs, SSE streaming, MSYS2 Windows CI fix (`4fc029f`), full-parity `/try/` workbench with `Qwen3.5-4B-q4f16_1-MLC` WebGPU, local folder picker, IndexedDB sessions, and Local Engine bridge. — **Complete**
- **Trial `@upwardops/thermal-q4` Integration (`dev` `2625aab`):** Self-contained vendored `@upwardops/thermal-q4` (`Qwen4-35B-A3B` C++23/WASM + WebGPU runtime) wired strictly inside `shell/src/trial/` with zero desktop bundle leakage. — **Complete (on `dev`, pending user testing)**
- **OS Sandbox Hardening & Secret Vault (`dev` `62dc6d2`):** Full `Deny > Ask > Allow` policy engine, honest OS capability reporting, direct `argv` + Job Object/PGID grandchild kill, env scrubbing, anti-self-escalation guards, Desktop & `/try/` Secret Vaults, post-execute redaction, Keys UI, Paste Guard, and `13/13` CTest + live Chromium verification. — **Complete (on `dev`, pending user testing before merge to `main` / release tag)**
- **Full-Stack Browser `/try/` — HF Shards + `PHP Flow Studio` `#/embed` Preview (`main` `2ac8350`):** Wired `https://huggingface.co/dawenwenL/Qwen4-35B-A3B-Thermal-Q4/resolve/main` as default `baseUrl`, synced optimized `@upwardops/thermal-q4` (`944329c`), added trial-only Inspector **Preview** panel + PHP/SQLite/browser automation tools (`shell/src/trial/php_preview_bridge.ts`, `0` `.wasm`/trial/PHP leaks in desktop `shell/dist/`), and proved 100%-browser full-stack build → live-preview → form POST + SQLite persistence + multi-route nav + `BLOCKED:SecurityError` Secret Vault isolation → PKZIP export live on RTX 4060 WebGPU. — **Complete & Deployed**
- **Intent-and-Guarantee Closed Loop (`dev` -> `main`):** Added Proactive Intent Collaborator (2–4 clarifying questions before emitting `proposal.md`), reusable parameterized Intent & Guarantee Template Factory (`.thermal/templates/<slug>.md` on desktop, IndexedDB in `/try/`, Templates modal + `/templates` + chat authoring), and automatic Post-Execution Intent Verification & Delivery Report (`PASS / WARN / FAIL` per-guarantee audit before `Completed`, logged as `delivery_report` and rendered in Intent, Execution, and Inspector Docs). Verified with `14/14` CTest, `0` desktop leakage, and live `/try/` E2E. — **Complete**
