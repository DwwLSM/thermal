# Thermal Engineering Log (`docs/engineering-log.md`)

Append-only record of verified implementation facts, platform/security quirks, edge-case fixes, and observed test/benchmark numbers for `DwwLSM/thermal`.

---

## 2027-01-02 — `@upwardops/thermal-q4` `/try/` Integration (`dev` `2625aab`)

### Architecture & Bundle Hygiene
- Integrated the standalone `Qwen4-35B-A3B` C++23/WASM + WebGPU engine (`@upwardops/thermal-q4`) as a built-in provider (`id: "thermal-q4-webgpu"`, `preset: "thermal-q4"`) strictly inside `shell/src/trial/`:
  - Self-contained assembled runtime vendored under `shell/src/trial/vendor/thermal-q4/` (`thermal-q4-st.wasm` = `518.74 kB` / `122.75 kB` gzip; optional COI `-pthread` `thermal-q4-mt` worker).
  - Kept standalone CI (`pages.yml`) independent of sibling `file:../../thermal-q4` paths.
  - Configurable CORS + HTTP-Range `base_url` (local Range server or Hugging Face Hub), manifest reachability check, and progressive OPFS boot (repeat boots skip SHA-256 re-hashing via cached `verified_shards.json`).
- **Desktop bundle isolation verified:** `pnpm build` (`shell/dist/`) contains `0` references to `web-llm`, `MLCEngine`, `UmaResidentEngine`, `createThermalQ4Engine`, `thermal-q4-st`, or `thermal-q4-mt`.

### Edge Case Fixed
- **TypeScript `TS7016` with `moduleResolution: "Bundler"`:** Importing `./vendor/thermal-q4/index.mjs` required `index.d.mts` adjacent to `index.mjs` (not only `index.d.ts`). Emitted both `index.d.ts` and `index.d.mts`, bringing `pnpm typecheck` back to `0` errors.

---

## 2027-01-02 — OS Sandbox Hardening & First-Class Secret Vault (`dev` `62dc6d2`)

### Platform Isolation Tiers (Honest Capability Reporting)
`probe_os_sandbox_capabilities()` in `core/src/sandbox.cpp` reports exact host boundaries via `GET /api/sandbox`, `GET /api/config`, and the UI topbar Sandbox Status Badge (`full` | `partial` | `none`):

| Platform | Backend String | Isolation Level | Enforced Guarantees |
| :--- | :--- | :--- | :--- |
| **Linux (with `bwrap`)** | `linux-bwrap` / `linux-bwrap+landlock` | `full` | Mount namespace (`--ro-bind / /`, `--bind <ws> <ws>`), `--unshare-net` (unless `allow_network`), `--die-with-parent`, POSIX PGID kill, direct `execve`, scrubbed env |
| **Linux (without `bwrap`)** | `linux-landlock+pgid` / `linux-pgid` | `partial` | POSIX `setpgid` + `kill(-pid, SIGKILL)` process-tree kill, direct `execve`, scrubbed env |
| **macOS (with `sandbox-exec`)** | `macos-seatbelt` | `full` | Seatbelt profile restricting `file-write*` to workspace + `/tmp` and denying `network*` unless approved, POSIX PGID kill, direct `execve`, scrubbed env |
| **macOS (without `sandbox-exec`)** | `macos-pgid` | `partial` | POSIX PGID kill, direct `execve`, scrubbed env |
| **Windows** | `windows-job+restricted-token` (or `windows-job-object`) | `partial` | Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), `CreateRestrictedToken(DISABLE_MAX_PRIVILEGE)` + `CreateProcessAsUserW` (fallback `CreateProcessW`), direct native `.exe` argv spawn (no `cmd.exe`), scrubbed Unicode env block. Honestly reports `network_isolated=false`, `filesystem_confined=false` |
| **Browser `/try/`** | `browser-web-worker` | `partial` | Sandboxed Web Worker execution + VFS / File System Access API boundary + isolated IndexedDB Web Crypto vault |

### Policy Engine & Anti-Self-Escalation Contracts
- **Precedence:** `Deny > Ask > Allow`, fail-closed by default. Headless/unattended `Ask` decisions auto-deny (`"Ask decision auto-denied (fail-closed unattended)"`).
- **Modes:** `read-only` (blocks `edit_file` and mutating commands), `workspace-write` (default; network commands evaluate to `Ask` unless `allow_network=true`), `danger-full-access` (explicit opt-in).
- **Strict Mode:** Hard-blocks command execution whenever `capabilities.level == IsolationLevel::None`.
- **Anti-Self-Escalation Guards:** Checked in `is_anti_self_escalation_path()` (`core/src/tools.cpp`), `PlanPreFilter::evaluate()` (`core/src/prefilter.cpp`), `AtomicToolRuntime::set_approved_allowlist()`, `AtomicToolRuntime::edit_file_impl()`, and mirrored in `shell/src/trial/gates.ts`. Blocks `.git/hooks`, `.git/*`, `.thermal/*`, `proposal.md`, and canonicalized paths inside host config/vault/credential dirs (`~/.thermal`, `~/.ssh`, `~/.aws`, `~/.gnupg`).

### Secret Vault Storage & Redaction Contracts
- **Desktop (`core/src/secret_vault.cpp`):**
  - Default user vault uses OS-native credential storage (`CredWriteW`/`CredReadW`/`CredDeleteW` on Windows; Security.framework Keychain on macOS) with plaintext-free metadata in `vault_meta.json`.
  - Linux, fallback, and isolated test dirs use OpenSSL `AES-256-GCM` encrypted `vault.enc` (`THV1` envelope: 4B magic + 12B IV + 16B tag + ciphertext) + 32-byte `vault.key` (`0600` on POSIX).
  - Masking format: `hf_••••ceM` (first 3 + `••••` + last 3; `••••` for length `<= 7`).
- **Browser `/try/` (`shell/src/trial/secret_vault.ts`):**
  - `IndexedDB` (`thermal_secret_vault_v1`) encrypted via Web Crypto `AES-GCM-256` with a **non-extractable** `CryptoKey` (`extractable: false`), surviving reloads with zero passphrase prompt.
  - Optional **Session-only** toggle moves active keys to memory and wipes persisted `IndexedDB` rows for shared-machine hygiene.
  - Strictly excluded from `vfs.ts`, `zip.ts`, and preview `<iframe>`s.
- **Blind Injection & Deterministic Redaction:**
  - Prompts include secret **names** only (`Available secrets: ...`); enabled values are injected exclusively into scrubbed child-process / Web Worker environments.
  - `SecretRedactor` (C++23) & `BrowserSecretVault.redactString/redactValue` (TS) scrub plaintext, URL-encoded (upper/lower `%XX`), Standard Base64 (padded/unpadded), and Base64URL encodings as `[REDACTED:<NAME>]` across tool `stdout`/`stderr`, errors, verification results, and `JsonlEventLog::append()`.
- **UI & Paste Guard:**
  - Prominent **Keys** access (sidebar footer, topbar button, `/keys`, `Ctrl+K`), common slot chips (`HF_TOKEN`, `GITHUB_TOKEN`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`), per-secret session authorization toggle, and **Chat-Composer Paste Guard** (`shell/src/secret_patterns.ts`) offering one-click **Move to Keys & Replace** (`$KEY_NAME`).

### Edge Cases Caught & Fixed During Verification
1. **Quoted Semicolons vs. Shell Chaining (`core/src/sandbox.cpp`):**
   - *Symptom:* `test_sandbox_security` failed when running direct-argv `python -c "import os; print(...)"` because the initial metacharacter scanner rejected `;` even inside double quotes.
   - *Fix:* Made `;`, `|`, `&`, `>`, `<` quote-aware (always blocked outside quotes), kept `` ` ``, `$(`, `${`, `%VAR%`, `^`, `\r`, `\n`, `\0` blocked everywhere, and added a strict `.cmd`/`.bat` shim check rejecting any argument containing `&|><;^%!\r\n`.
2. **C++ Hex Escape Greedy Parsing (`tests/test_secret_vault.cpp`):**
   - *Symptom:* `"\xE2\x80\xA2ceM"` triggered `-Whex-escape-sequence` and parsed `\xA2ce` as an out-of-range hex escape.
   - *Fix:* Split adjacent literal as `"\xE2\x80\xA2" "ceM"`.
3. **Isolated Test Server Guard for OS Keychain (`core/src/http_server.cpp`):**
   - *Symptom:* Live browser verification with `THERMAL_CONFIG_DIR` / `THERMAL_VAULT_DIR` pointed at `%TEMP%` still activated Windows Credential Manager because `UserSettings::default_config_path()` also respects `THERMAL_CONFIG_DIR`, making `user_config_path_ == UserSettings::default_config_path()` true.
   - *Fix:* Updated `ThermalHttpServer` vault initialization to require `std::getenv("THERMAL_CONFIG_DIR") == nullptr && std::getenv("THERMAL_VAULT_DIR") == nullptr` before enabling OS keychain so isolated test servers always use the isolated AES-256-GCM file vault.

### Observed Test & Live Browser Verification Numbers (`62dc6d2`)
- **Native C++23 CTest (`build/`, g++ 14.2.0 UCRT64, zero warnings):** `13/13` passed (`100%`, `42.07 s` full suite):
  - `type_state_compile_and_runtime` (`0.05 s`), `openai_compat` (`0.05 s`), `jsonl_log` (`0.08 s`), `tool_gates` (`0.60 s`), `prefilter` (`0.25 s`), `circuit_breaker` (`0.04 s`), `git_rollback` (`3.73 s`), `headless_e2e` (`11.58 s`), `http_sse_bridge` (`11.92 s`; `8.04 s` post-fix), `bench_smoke` (`11.59 s`), `user_settings` (`0.06 s`), `sandbox_security` (`1.61 s`; `1.22 s` post-fix — verifies Win32 Job Object grandchild teardown on timeout & cancel, env scrubbing, Strict Mode, `.git/hooks`/`.thermal/` guards, `Deny > Ask > Allow`), `secret_vault` (`0.42 s`; `0.95 s` post-fix — verifies AES-256-GCM persistence, blind injection, plaintext/URL/Base64 redaction in stdout/stderr/JSONL, `/api/secrets` & `/api/sandbox`).
- **Frontend Builds & Bundle Hygiene:**
  - `pnpm typecheck`: `0` errors.
  - Desktop `pnpm build` (`shell/dist/`): `551 ms`, `index.js` = `119.04 kB` (`28.58 kB` gzip), `index.css` = `33.83 kB` (`6.52 kB` gzip); verified `0` references to `web-llm`, `MLCEngine`, `UmaResidentEngine`, `createThermalQ4Engine`, `thermal-q4-st`, `thermal-q4-mt`, `BrowserSecretVault`, or `thermal_secret_vault_v1`.
  - Trial `pnpm build:trial` (`site/try/`): `7.30 s`, `thermal-q4-st.wasm` = `518.74 kB` (`122.75 kB` gzip), `web_bridge.js` = `116.30 kB` (`32.04 kB` gzip).
- **Live Chromium Verification (`0` console errors on both origins):**
  - **Desktop (`http://127.0.0.1:7796`):** Verified topbar badge `"workspace-write · partial"`, Settings → Permissions card `"OS Isolation: PARTIAL · windows-job+restricted-token"` (`Tree-kill: ✓ · Env scrub: ✓ · Net: ✕ · FS: ✕`), Paste Guard (`hf_••••ceM` → `$HF_TOKEN`), Keys reload persistence, toggle, and delete.
  - **Online `/try/` (`http://127.0.0.1:7797/thermal/try/`):** Verified `"workspace-write · partial"`, Paste Guard (`ghp••••321` → `$GITHUB_TOKEN`), Keys backend `"IndexedDB · Web Crypto AES-GCM (Non-extractable)"`, Session-only toggle, reload persistence in IndexedDB, zero secret files in VFS, and delete.

---

## `/try/` Hugging Face Shards + `PHP Flow Studio` `#/embed` Preview & Full-Stack RTX 4060 E2E (`dev`, target `v0.1.2`, 2027-01-02)

### 1. What Changed (Strictly Inside `shell/src/trial/` + Trial-Only Inspector Tab)
- **Public HF Hub Default Shards (`shell/src/trial/thermal_q4_engine.ts`):** Set `THERMAL_Q4_DEFAULT_BASE_URL` to `https://huggingface.co/dawenwenL/Qwen4-35B-A3B-Thermal-Q4/resolve/main` (keeping local HTTP Range mirror override in Settings), updated vendored `@upwardops/thermal-q4` from `DwwLSM/thermal-q4` `dev` (`944329c`, with Tier-2 Host RAM cache, `K_SPLIT=16` GEMV, grouped MoE, and 2-tier staging ring), defaulted `reasoningEffort: "none"` (preventing `<think>` token exhaustion in short agent turns), and raised `maxKvTokens` to `4096`.
- **`PHP Flow Studio` `#/embed` Bridge & Visible Preview Panel (`shell/src/trial/php_preview_bridge.ts`, `shell/src/trial/browser_backend.ts`, `shell/src/components/inspector.ts`, `shell/src/main.ts`):**
  - Mounted a persistent `#thermal-php-preview-layer` overlay aligned over `#php-preview-host` in the trial-only Inspector **Preview** tab (`URL`, `Go`, `Lint`, `Reset DB`, HTTP/PHP/JS/SQL badges) so UI re-renders never reload PHP-Wasm.
  - Added compact agent tools (`php_lint`, `php_db`, `browser_action`, plus direct aliases) and real `php -l` acceptance execution in `run_cmd` (strictly returning `exit_code: 1` if zero `.php` files exist).
  - Maintained strict secret isolation: filters `.git/*`, `.thermal/*`, `proposal.md`, `plan.md`, never passes `BrowserSecretVault` values to the embed bridge, and runs user-site HTML inside an opaque-origin `<iframe srcDoc sandbox="allow-scripts allow-forms">` (`window.indexedDB.open(...)` throws `SecurityError`).
  - Caught & fixed a real PHP 8.3 compatibility gap during live E2E (`Uncaught Error: Call to undefined function StudioApp\mysqli_report()` -> added `mysqli_report()`, `MYSQLI_REPORT_*`, and `mysqli_sql_exception` to `DwwLSM/php-flow-studio` `dev` @ `fdc0840`).

### 2. Build Hygiene & Full-Stack RTX 4060 E2E Verification
- **Builds & Desktop Isolation Audit:**
  - `npm --prefix shell run typecheck`: `0` errors.
  - Desktop `npm --prefix shell run build` (`shell/dist/`): `182 ms`, `14` modules, `index.js` = `119.14 kB` (`28.61 kB` gzip); verified **`0` `.wasm` files** and **`0` references** to `php_preview`, `php-flow-studio`, `php-embed`, `php_lint`, `php_db`, `browser_action`, `huggingface.co`, `BrowserSecretVault`, `engine_worker`, `expert_worker`, `ple_worker`, `thermal-q4-st`, `thermal-q4-mt`, `php_engine`, or `@mlc-ai`.
  - Trial `npm --prefix shell run build:trial` (`site/try/`): `3.91 s`, `engine_worker` = `155.20 kB`, `thermal-q4-st.wasm` = `518.74 kB` (`122.75 kB` gzip).
- **Live 100%-Browser Full-Stack E2E Proof (RTX 4060 Laptop `nvidia/lovelace` + Chrome Headless WebGPU):**
  1. Verified fresh default `thermal-q4-webgpu` `base_url` = `https://huggingface.co/dawenwenL/Qwen4-35B-A3B-Thermal-Q4/resolve/main` and stored canary secret in `indexeddb-aes-gcm-non-extractable` Secret Vault.
  2. Loaded `@upwardops/thermal-q4` (`Qwen4-35B-A3B-Q4B`, `DISCRETE_VRAM_LRU`, `WASM-ST`, `PLE=opfs`) in **`9.0 s`** via local Range mirror override.
  3. Executed `Thermal /try/`'s real Proposal → Plan → VerifyPlan → ApprovePlan (**Executing**) loop powered live by `Thermal-Q4`: **`3` turns** (`read_file` × 4 → `write_file` × 4 → `php -l` acceptance `exit_code: 0`), `7,755` input / `1,264` output tokens, **`0` rejections**, **`0` escalations**, `phase: "Completed"`, creating `index.php`, `about.php`, `style.css`, and `app.js`.
  4. Verified visible Inspector → Preview overlay (`previewVisible: true`), `php_lint` (`No syntax errors detected` on both PHP files), `GET /index.php` (`status: 200`, `0` PHP/JS errors), form `POST` (`"Ship Thermal-Q4 on RTX 4060"`) → PRG redirect `/index.php?added=1` + JS `fetch('/index.php?api=1')` (`"Count: 1"`), `db_inspect` + `db_query` (`sqlRowCount: 1`), multi-route click `/about.php` (`"About Tasks"`) → `/index.php` persistence (`0` PHP/JS/page errors), strict Secret Vault isolation (`idbIsolation: "BLOCKED:SecurityError"`, `canaryLeaked: false`), and valid PKZIP workspace export (`6,774 B`, `zipMagic: true`, all 4 files present, `zipHasCanary: false`).

---

## Intent-and-Guarantee Closed Loop (`dev` -> `main`, 2027-01-02)

### 1. Architecture Implemented (Desktop `thermal-core` + Online `/try/`)
- **Proactive Intent Collaborator (`core/include/thermal/prompts.hpp`, `core/src/http_server.cpp`, `shell/src/trial/browser_backend.ts`):**
  - Proposal-phase prompt now explicitly checks for open product/data/UI/security/acceptance choices and asks 2–4 concise numbered clarifying questions with concrete defaults before emitting `proposal.md` (`## Objective`, `## Invariants`, `## Non-Goals`, `## Acceptance`), and supports co-authoring parameterized `template` blocks directly from chat.
- **Intent & Guarantee Template Factory (`core/include/thermal/intent_template.hpp`, `core/src/intent_template.cpp`, `shell/src/trial/template_store.ts`, `shell/src/components/templates.ts`):**
  - Persists reusable parameterized `{{param}}` templates under `.thermal/templates/<slug>.md` (desktop, write-protected from executing agents via anti-self-escalation path guards) and IndexedDB `thermal_templates_v1` (`/try/`), exposed via `/api/templates*`, Sidebar/Topbar **Templates**, `/templates`, `Ctrl+K`, and one-click **Save as Template**.
- **Automatic Post-Execution Intent Verification & Delivery Report (`core/include/thermal/intent_audit.hpp`, `core/src/intent_audit.cpp`, `core/src/harness.cpp`, `core/src/http_server.cpp`, `shell/src/trial/gates.ts`, `shell/src/trial/browser_backend.ts`, `shell/src/components/stage.ts`, `shell/src/components/inspector.ts`):**
  - After `Verifying` exits with code `0` and before transitioning to `Completed`, automatically bundles changed files, diff summary, verification command outputs, and preview/lint diagnostics (when `.php` files exist) back to the Intent/Proposal side, emits a `delivery_report` event on the `intent` stream (with deterministic Non-Goal hard checks enforced even when LLM semantic auditing runs), and renders per-guarantee `PASS / WARN / FAIL` Delivery Reports in Intent, Execution, and Inspector Docs (`Report`).

### 2. Edge Case Caught & Fixed During CTest
- **Harness-artifact false positive in git-status Delivery Audit (`core/src/http_server.cpp`):** `test_intent_closed_loop` caught that `git status --porcelain` listed untracked `.thermal/` (templates written by the Intent side), `runs/`, and `proposal.md` (written by `instantiate_template` before execution), which triggered a false protected-path `FAIL` during post-execution audit. Filtered `.thermal/`, `runs/`, and `plan.md`, and only flag `proposal.md` if on-disk `proposal.md` actually mutated relative to the pre-execution approved proposal.

### 3. Verified Results
- **C++23 CTest (`g++ 13.1.0` UCRT64, `0` warnings):** `14/14` passed (`14.10 s`), including new `intent_closed_loop` (`1.52 s`).
- **Frontend Builds & Desktop Isolation:**
  - `npm --prefix shell run typecheck`: `0` errors.
  - Desktop `npm --prefix shell run build` (`shell/dist/`): `191 ms`, `15` modules, `index.js` = `136.61 kB` (`32.71 kB` gzip), `DESKTOP_WASM_COUNT=0`, `DESKTOP_LEAK_COUNT=0`.
  - Trial `npm --prefix shell run build:trial` (`site/try/`): `3.86 s`, `thermal-q4-st.wasm` = `518.74 kB` (`122.75 kB` gzip).
- **Live `/try/` Closed-Loop E2E (`verify_stage2_try.mjs`, `0` console/page errors):** Verified proactive clarifying questions (`askedClarifying: true`) -> aligned `proposal.md` (`generatedProposal: true`), chat + UI modal Template authoring & IndexedDB persistence (`savedViaChat: "custom-guarantee-track"`, `modalVisible: true`, `instOk: true`), and automatic Post-Execution Intent Verification + Delivery Report (`finalPhase: "Completed"`, `deliveryVerdict: "PASS"`, `4` checks, `reportCardRendered: true`, `delivery_report` / `template_saved` / `template_instantiated` events recorded).

---

## Clean Uncluttered UX, Template-Bound On-Demand Runtimes & `/try/` Polish (`dev` -> `main`, 2027-01-02)

### 1. What Changed
- **Template-Bound On-Demand Runtimes:** Added optional `runtime` (`none` | `php-preview`) metadata to `IntentTemplate` and `active_runtime` to session state on both Desktop (`core/include/thermal/intent_template.hpp/.cpp`, `core/src/http_server.cpp`) and `/try/` (`shell/src/trial/template_store.ts`, `shell/src/trial/browser_backend.ts`, `shell/src/components/templates.ts`). Marked built-in `php-sqlite-webapp` with `runtime: php-preview`. Default `/try/` Inspector hides `Preview` and does not mount `#thermal-php-preview-layer` or expose PHP tools until a `php-preview` template is instantiated, a `.php` file exists, or the chat/`proposal.md` requests a PHP/web app.
- **Layout Decluttering, Clipping & SVG Fixes:** Removed duplicate `Templates`/`Keys` buttons from topbar (living cleanly in a 2×2 left sidebar footer that never overflows into the bottom status bar); kept `.topbar` strictly single-row (`white-space: nowrap`) with compact sandbox pill; fixed Templates modal full-width `.modal-head` & single-line `.tmpl-track-pill`; tightened Inspector `Docs` toolbar (`Edit`, `Template`, `Send`) for zero right-edge clipping; added soft word-wrap for `.md`/`.txt` in `Files`; added `.drawer-backdrop` behind `Execution Slide-Over`; replaced all `U+2715` (`✕`) characters across `shell/src/` with crisp inline SVGs (`shell/src/icons.ts`).
- **First-Time Ergonomics:** Renamed `Push to Exe →` / `Apply & Push to Exe →` to `Send to Execution →` / `Apply & Execute →`; fixed footer model-readiness status to display neutral `Ready · Select Model` when browser WebGPU is unloaded/unavailable (instead of green `Connected` / `API Ready`); preserved `#composer-input` text on failed sends.

### 2. Verification
- **C++23 CTest (`g++ 13.1.0` UCRT64, `0` warnings):** `14/14` passed (`14.50 s`), including `runtime` metadata assertions in `intent_closed_loop`.
- **Frontend & Leakage Audit:** `typecheck` `0` errors; desktop `shell/dist/` = `138.31 kB` (`16` modules), `DESKTOP_WASM_COUNT=0`, `DESKTOP_LEAK_COUNT=0`; `build:trial` clean.
- **Live Chromium Layout & UX E2E (`verify_ux_polish.mjs` @ `1280×820` with both Sidebar + Inspector open, `0` console/page errors):** `17/17` assertions passed (`defaultNoPreviewLayer`, `defaultPreviewTabHidden`, `neutralFooterWhenUnloaded`, `hasSendToExecCopy`, `noDuplicateTopbarBtns`, `preservedComposer`, `topbarSingleRowNoClip`, `sbFooterNoOverlap`, `docsToolbarNoClip`, `markdownSoftWrap`, `hasDrawerBackdrop`, `modalHeaderFullWidth`, `pillsSingleLine`, `noU2715InDom`, `applyExecCopy`, `previewTabAppeared`, `previewLayerMounted`).

