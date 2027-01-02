import { countDiffStats, renderUnifiedDiff } from "../diff_view";
import { escapeHtml, guessLanguageFromPath, highlightCode, renderMarkdown } from "../markdown";
import type { DetectedSecret } from "../secret_patterns";
import type {
  DeliveryReport,
  EventRecord,
  LayoutMode,
  LocalEngineStatus,
  MaskedUserConfig,
  SandboxInfoReply,
  SessionState,
  StageMode,
  WebGpuStatus,
} from "../types";

export interface StreamingOverlay {
  intentText: string;
  intentReasoning: string;
  execText: string;
  execReasoning: string;
}

export interface PopoverOption {
  label: string;
  desc: string;
  insert: string;
  isCommand?: boolean;
}

function renderToolCard(ev: EventRecord): string {
  const payload = ev.payload;
  const tool = String(payload.tool ?? "tool");
  const args = (payload.args as Record<string, unknown> | undefined) ?? {};
  const data = (payload.data as Record<string, unknown> | undefined) ?? {};
  const ok = ev.type !== "tool_blocked" && payload.ok !== false;
  const err = String(payload.error ?? payload.reason ?? "");

  let badgeLabel = tool;
  let badgeCls = "read";
  let target = "";
  let rightHtml = "";
  let bodyHtml = "";
  const defaultOpen = !ok;

  if (tool === "read_file") {
    badgeLabel = "Read";
    badgeCls = "read";
    target = String(args.path ?? data.path ?? "");
    const lines = Number(data.total_lines ?? 0);
    rightHtml = lines > 0 ? `<span style="color:var(--text-muted)">${lines} lines</span>` : "";
    const preview = String(data.preview ?? data.content ?? "");
    if (preview) {
      const lang = guessLanguageFromPath(target);
      bodyHtml = `<pre class="tool-pre"><code>${highlightCode(preview, lang)}</code></pre>`;
    }
  } else if (tool === "list_dir" || tool === "glob") {
    badgeLabel = tool === "glob" ? "Glob" : "List";
    badgeCls = "search";
    target = String(args.pattern ?? args.path ?? ".");
    const files = (data.files as string[] | undefined) ?? [];
    const entries = (data.entries as Array<{ path: string; type: string }> | undefined) ?? [];
    const count = files.length || entries.length;
    rightHtml = `<span style="color:var(--text-muted)">${count} items</span>`;
    const listText =
      files.length > 0
        ? files.join("\n")
        : entries.map((e) => `${e.type === "dir" ? "▸ " : "  "}${e.path}`).join("\n");
    bodyHtml = `<pre class="tool-pre">${escapeHtml(listText || "(empty)")}</pre>`;
  } else if (tool === "search_repo" || tool === "grep") {
    badgeLabel = "Grep";
    badgeCls = "search";
    target = String(args.query ?? "");
    const matches = (data.matches as Array<{ path: string; line: number; text: string }> | undefined) ?? [];
    rightHtml = `<span style="color:var(--text-muted)">${matches.length} hits</span>`;
    const formatted = matches.map((m) => `${m.path}:${m.line}: ${m.text}`).join("\n");
    bodyHtml = `<pre class="tool-pre">${escapeHtml(formatted || "No matches")}</pre>`;
  } else if (tool === "edit_file" || tool === "write_file") {
    badgeLabel = tool === "write_file" ? "Write" : "Edit";
    badgeCls = ok ? "edit" : "blocked";
    target = String(args.path ?? data.path ?? "");
    const diff = String(data.diff ?? "");
    if (diff) {
      const stats = countDiffStats(diff);
      rightHtml = `<span class="stat-add">+${stats.added}</span> <span class="stat-del">-${stats.removed}</span>`;
      bodyHtml = renderUnifiedDiff(diff);
    } else if (ok) {
      const bytes = Number(data.bytes ?? 0);
      rightHtml = `<span style="color:var(--green)">${bytes} B</span>`;
      bodyHtml = `<pre class="tool-pre">Updated ${escapeHtml(target)}</pre>`;
    }
  } else if (tool === "run_cmd") {
    badgeLabel = "Terminal";
    badgeCls = ok ? "cmd" : "blocked";
    target = String(args.command ?? data.command ?? "");
    const exitCode = data.exit_code !== undefined ? Number(data.exit_code) : null;
    const dur = Number(data.duration_ms ?? 0);
    if (exitCode !== null) {
      rightHtml =
        `<span style="color:var(--text-muted)">${dur}ms</span>` +
        `<span class="exit-pill ${exitCode === 0 ? "ok" : "fail"}">exit ${exitCode}</span>`;
    }
    const out = String(data.stdout ?? "");
    const stderr = String(data.stderr ?? "");
    const combined = [out, stderr ? `[stderr]\n${stderr}` : ""].filter(Boolean).join("\n");
    bodyHtml = `<pre class="tool-pre">${escapeHtml(combined || "(no output)")}</pre>`;
  } else if (tool === "draft_plan" || tool === "update_plan") {
    badgeLabel = tool === "draft_plan" ? "Draft Plan" : "Update Plan";
    badgeCls = "edit";
    target = "plan.md";
    const planText = String(payload.plan_md ?? "");
    bodyHtml = planText
      ? `<div style="padding:12px">${renderMarkdown(planText)}</div>`
      : `<pre class="tool-pre">plan.md written</pre>`;
  } else {
    target = JSON.stringify(args).slice(0, 80);
    bodyHtml = `<pre class="tool-pre">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`;
  }

  if (!ok) {
    badgeCls = "blocked";
    rightHtml = `<span class="exit-pill fail">blocked</span>`;
    bodyHtml = `<div class="tool-err-box">${escapeHtml(err || "Blocked by Thermal hard gate")}</div>`;
  }

  return `
    <details class="tool-card ${ok ? "" : "blocked"}" ${defaultOpen ? "open" : ""}>
      <summary>
        <div class="tool-card-left">
          <span class="tool-badge ${badgeCls}">${escapeHtml(badgeLabel)}</span>
          <span class="tool-target">${escapeHtml(target)}</span>
        </div>
        <div class="tool-card-right">${rightHtml}</div>
      </summary>
      <div class="tool-body">${bodyHtml}</div>
    </details>
  `;
}

function renderVerificationCard(ev: EventRecord): string {
  const cmd = String(ev.payload.command ?? "");
  const exitCode = Number(ev.payload.exit_code ?? -1);
  const dur = Number(ev.payload.duration_ms ?? 0);
  const out = String(ev.payload.stdout ?? "");
  const stderr = String(ev.payload.stderr ?? "");
  const combined = [out, stderr ? `[stderr]\n${stderr}` : ""].filter(Boolean).join("\n");
  const ok = exitCode === 0;
  return `
    <details class="tool-card ${ok ? "" : "blocked"}" ${ok ? "" : "open"}>
      <summary>
        <div class="tool-card-left">
          <span class="tool-badge ${ok ? "cmd" : "blocked"}">Verify</span>
          <span class="tool-target">$ ${escapeHtml(cmd)}</span>
        </div>
        <div class="tool-card-right">
          ${dur > 0 ? `<span style="color:var(--text-muted)">${dur}ms</span>` : ""}
          <span class="exit-pill ${ok ? "ok" : "fail"}">exit ${exitCode}</span>
        </div>
      </summary>
      <div class="tool-body"><pre class="tool-pre">${escapeHtml(combined || "(no output)")}</pre></div>
    </details>
  `;
}

export function renderDeliveryReportCard(report: DeliveryReport): string {
  const verdictCls =
    report.verdict === "PASS" ? "ok" : report.verdict === "WARN" ? "warn" : "fail";
  const dotCls =
    report.verdict === "PASS" ? "success" : report.verdict === "WARN" ? "warn" : "error";
  const cardCls =
    report.verdict === "PASS" ? "completed" : report.verdict === "WARN" ? "escalated" : "escalated";

  const checkRows = report.checks
    .map((c) => {
      const cls = c.status === "PASS" ? "ok" : c.status === "WARN" ? "warn" : "fail";
      return `
        <div class="delivery-check-row">
          <span class="exit-pill ${cls}">${escapeHtml(c.status)}</span>
          <div class="delivery-check-body">
            <div class="delivery-check-title">${escapeHtml(c.guarantee)}</div>
            <div class="delivery-check-evidence">${escapeHtml(c.evidence)}</div>
          </div>
        </div>
      `;
    })
    .join("");

  const fileChips = report.changed_files
    .map((f) => `<span class="file-chip">${escapeHtml(f)}</span>`)
    .join("");

  const cmdChips = report.verification_commands
    .map(
      (v) =>
        `<span class="file-chip">$ ${escapeHtml(v.command)} <span class="exit-pill ${
          v.exit_code === 0 ? "ok" : "fail"
        }">exit ${v.exit_code}</span></span>`
    )
    .join("");

  const pv = report.preview_diagnostics;
  const pvHtml = pv
    ? `<div class="delivery-meta-line">Preview: HTTP ${escapeHtml(String(pv.http_status ?? "—"))} · PHP lint ${
        pv.php_lint_ok === false ? "FAIL" : "OK"
      } · PHP Err ${pv.php_errors ?? 0} · JS Err ${pv.console_errors ?? 0} · SQL ${pv.sql_count ?? 0}</div>`
    : "";

  const notesHtml =
    report.residual_notes.length > 0
      ? `<div class="delivery-notes"><strong>Residual Notes:</strong><ul>${report.residual_notes
          .map((n) => `<li>${escapeHtml(n)}</li>`)
          .join("")}</ul></div>`
      : "";

  return `
    <div class="workflow-card delivery-report-card ${cardCls}" id="delivery-report-card">
      <div class="workflow-head">
        <div class="workflow-title">
          <span class="phase-dot ${dotCls}"></span>
          <span>Post-Execution Intent Verification · Delivery Report</span>
          <span class="exit-pill ${verdictCls}">${escapeHtml(report.verdict)}</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center">
          <span class="tmpl-track-pill">${report.auditor === "llm" ? "Intent Audit (LLM)" : "Deterministic Audit"}</span>
          <button type="button" class="btn btn-ghost btn-sm" data-open-doc="report">Open in Inspector</button>
        </div>
      </div>
      <div class="workflow-desc">${escapeHtml(report.summary)}</div>
      <div class="delivery-checks-list">${checkRows}</div>
      ${fileChips ? `<div class="workflow-chips">${fileChips}</div>` : ""}
      ${cmdChips ? `<div class="workflow-chips">${cmdChips}</div>` : ""}
      ${pvHtml}
      ${notesHtml}
    </div>
  `;
}

function renderIntentStream(params: {
  state: SessionState | null;
  config: MaskedUserConfig | null;
  streaming: StreamingOverlay;
  hasKey: boolean;
  isTrial: boolean;
  webGpuStatus?: WebGpuStatus | null;
  localEngineStatus?: LocalEngineStatus | null;
}): string {
  const { state, config, streaming, hasKey, isTrial, webGpuStatus, localEngineStatus } = params;
  const msgs = state?.intent_messages ?? [];
  const items: string[] = [];

  const usingWebGpu =
    isTrial &&
    !localEngineStatus?.connected &&
    !config?.mock_mode &&
    (config?.intent_provider_id === "browser-webgpu" ||
      config?.l2_provider_id === "browser-webgpu" ||
      config?.intent?.base_url === "webgpu://local");

  if (msgs.length === 0 && !streaming.intentText && !streaming.intentReasoning) {
    const gpuPct = Math.round((webGpuStatus?.progress ?? 0) * 100);
    const gpuModel = config?.intent?.model || webGpuStatus?.modelId || "Qwen3.5-4B-q4f16_1-MLC";
    const gpuShort = gpuModel.split("-").slice(0, 2).join("-") || "Qwen3.5-4B";

    let heroCta = "";
    if (!hasKey && !isTrial) {
      heroCta = `<button type="button" class="btn btn-primary" id="btn-hero-configure">Configure Model Provider</button>`;
    } else if (usingWebGpu && webGpuStatus && webGpuStatus.state !== "ready") {
      heroCta = `
        <div class="webgpu-hero-card">
          <div class="webgpu-box-head">
            <span class="phase-dot ${
              webGpuStatus.state === "loading"
                ? "running"
                : webGpuStatus.supported
                  ? "warn"
                  : "error"
            }"></span>
            <span>${
              webGpuStatus.state === "loading"
                ? `Loading ${escapeHtml(gpuModel)} (${gpuPct}%)`
                : webGpuStatus.supported
                  ? `On-Device WebGPU · ${escapeHtml(gpuModel)}`
                  : "WebGPU Unavailable in This Browser"
            }</span>
          </div>
          <div class="webgpu-progress-text">${escapeHtml(webGpuStatus.progressText)}</div>
          ${
            webGpuStatus.state === "loading"
              ? `<div class="webgpu-progress-track"><div class="webgpu-progress-fill" style="width:${Math.max(3, gpuPct)}%"></div></div>`
              : ""
          }
          <div class="webgpu-hero-actions">
            ${
              webGpuStatus.supported
                ? `<button type="button" class="btn btn-primary btn-sm" id="btn-hero-load-webgpu" ${webGpuStatus.state === "loading" ? "disabled" : ""}>${
                    webGpuStatus.state === "loading"
                      ? `Loading… ${gpuPct}%`
                      : `Load ${escapeHtml(gpuShort)} (WebGPU, ~2.4 GB cached locally)`
                  }</button>`
                : ""
            }
            <button type="button" class="btn btn-ghost btn-sm" id="btn-hero-configure">External API / Local Engine</button>
          </div>
        </div>
      `;
    }

    items.push(`
      <div class="empty-hero">
        <div class="empty-logo">T</div>
        <h2>What are we building?</h2>
        <p>Describe your task to scope a grounded <code>proposal.md</code>, or jump straight into Execution under L1/L2 hard gates.</p>
        ${heroCta}
        <div class="starter-chips">
          <button type="button" class="starter-chip" data-starter="Inspect this repository and draft a proposal to fix the failing test.">Fix failing test</button>
          <button type="button" class="starter-chip" data-starter="Review the workspace architecture and suggest a focused refactoring proposal.">Refactor module</button>
          <button type="button" class="starter-chip" data-starter="Help me create a reusable parameterized Intent & Guarantee Template for my workflow.">Create Intent Template</button>
        </div>
      </div>
    `);
  }

  for (const m of msgs) {
    if (m.role === "user") {
      items.push(`
        <div class="msg-row user">
          <div class="msg-bubble-user">${escapeHtml(m.content)}</div>
        </div>
      `);
    } else {
      items.push(`
        <div class="msg-row">
          <div class="msg-assistant">
            <div class="msg-author-row">
              <span class="msg-author-dot">T</span>
              <span>Thermal · Intent</span>
            </div>
            ${
              m.reasoning
                ? `<details class="thinking-card"><summary><span>◇</span><span>Reasoning</span></summary><div class="thinking-body">${escapeHtml(m.reasoning)}</div></details>`
                : ""
            }
            <div class="msg-content">${renderMarkdown(m.content)}</div>
          </div>
        </div>
      `);
    }
  }

  if (streaming.intentReasoning || streaming.intentText) {
    items.push(`
      <div class="msg-row">
        <div class="msg-assistant">
          <div class="msg-author-row">
            <span class="msg-author-dot">T</span>
            <span>Thermal · Intent</span>
          </div>
          ${
            streaming.intentReasoning
              ? `<details class="thinking-card" open><summary><span>◇</span><span>Thinking…</span></summary><div class="thinking-body">${escapeHtml(streaming.intentReasoning)}</div></details>`
              : ""
          }
          <div class="msg-content">${renderMarkdown(streaming.intentText)}<span class="streaming-cursor"></span></div>
        </div>
      </div>
    `);
  }

  // Inline Thermal Workflow Card: Proposal Ready -> 1-click Push to Exe
  if (state?.proposal_md?.trim() && (state.phase === "Idle" || state.phase === "Completed" || state.phase === "Halted")) {
    const firstLine =
      state.proposal_md
        .split("\n")
        .find((l) => l.trim() && !l.startsWith("#"))
        ?.trim() ?? "proposal.md is ready to hand off to Execution.";
    items.push(`
      <div class="workflow-card">
        <div class="workflow-head">
          <div class="workflow-title"><span class="phase-dot success"></span>Proposal Ready</div>
          <div style="display:flex;gap:6px">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-save-proposal-as-template">Save as Template</button>
            <button type="button" class="btn btn-ghost btn-sm" data-open-doc="proposal">Inspect proposal.md</button>
          </div>
        </div>
        <div class="workflow-desc">${renderMarkdown(firstLine.slice(0, 180))}</div>
        <div class="workflow-actions">
          <button type="button" class="btn btn-primary" id="btn-push-proposal" ${state.busy ? "disabled" : ""}>Push to Exe →</button>
        </div>
      </div>
    `);
  }

  if (state?.delivery_report) {
    items.push(renderDeliveryReportCard(state.delivery_report));
  }

  return items.join("");
}

function renderExecutionStream(params: {
  state: SessionState | null;
  events: EventRecord[];
  streaming: StreamingOverlay;
}): string {
  const { state, events, streaming } = params;
  const items: string[] = [];
  const execEvents = events.filter(
    (e) =>
      !e.type.endsWith("_delta") &&
      e.type !== "session_meta" &&
      e.type !== "intent_chat_turn" &&
      e.type !== "intent_chat_error"
  );

  if (execEvents.length === 0 && !streaming.execText && !streaming.execReasoning) {
    items.push(`
      <div class="empty-hero">
        <div class="empty-logo">E</div>
        <h2>Execution Stage</h2>
        <p>Push a proposal from Intent to inspect the repo, draft <code>plan.md</code>, verify through Stage 1/2 gates, and execute under L1/L2 controls.</p>
        ${
          state?.proposal_md?.trim()
            ? `<button type="button" class="btn btn-primary" id="btn-push-proposal-exec">Push Proposal to Exe →</button>`
            : `<button type="button" class="btn btn-ghost" id="btn-go-intent">Switch to Intent Chat</button>`
        }
      </div>
    `);
  }

  for (const ev of execEvents) {
    if (ev.type === "llm_turn") {
      const content = String(ev.payload.content ?? "");
      const reasoning = String(ev.payload.reasoning ?? "");
      const model = String(ev.payload.model ?? ev.tier ?? "");
      if (content || reasoning) {
        items.push(`
          <div class="msg-row">
            <div class="msg-assistant">
              <div class="msg-author-row">
                <span class="msg-author-dot">${escapeHtml(ev.tier || "E")}</span>
                <span>${escapeHtml(model || "Thermal Exe")} · ${escapeHtml(ev.phase)}</span>
              </div>
              ${
                reasoning
                  ? `<details class="thinking-card"><summary><span>◇</span><span>Reasoning</span></summary><div class="thinking-body">${escapeHtml(reasoning)}</div></details>`
                  : ""
              }
              ${content ? `<div class="msg-content">${renderMarkdown(content)}</div>` : ""}
            </div>
          </div>
        `);
      }
    } else if (ev.type === "tool_call" || ev.type === "tool_blocked") {
      items.push(renderToolCard(ev));
    } else if (ev.type === "verification_result") {
      items.push(renderVerificationCard(ev));
    } else if (ev.type === "circuit_breaker_halt") {
      items.push(`
        <div class="workflow-card escalated">
          <div class="workflow-head">
            <div class="workflow-title"><span class="phase-dot error"></span>Circuit Breaker Halted</div>
          </div>
          <div class="workflow-desc">${escapeHtml(String(ev.payload.detail ?? ev.payload.reason ?? "Execution halted"))}</div>
        </div>
      `);
    }
  }

  if (streaming.execReasoning || streaming.execText) {
    items.push(`
      <div class="msg-row">
        <div class="msg-assistant">
          <div class="msg-author-row">
            <span class="msg-author-dot">${escapeHtml(state?.tier || "E")}</span>
            <span>Thermal · ${escapeHtml(state?.phase || "Running")}</span>
          </div>
          ${
            streaming.execReasoning
              ? `<details class="thinking-card" open><summary><span>◇</span><span>Thinking…</span></summary><div class="thinking-body">${escapeHtml(streaming.execReasoning)}</div></details>`
              : ""
          }
          ${
            streaming.execText
              ? `<div class="msg-content">${renderMarkdown(streaming.execText)}<span class="streaming-cursor"></span></div>`
              : ""
          }
        </div>
      </div>
    `);
  }

  // Inline Thermal Workflow Card: Plan Verification (Stage 1 / Stage 2)
  if (state?.phase === "IntentAudit" && state.prefilter) {
    const allowChips = state.prefilter.allowlist
      .map((p) => `<span class="file-chip">${escapeHtml(p)}</span>`)
      .join("");
    items.push(`
      <div class="workflow-card verified">
        <div class="workflow-head">
          <div class="workflow-title"><span class="phase-dot success"></span>Plan Verified (Stage 1 &amp; 2 Passed)</div>
          <button type="button" class="btn btn-ghost btn-sm" data-open-doc="plan">View plan.md</button>
        </div>
        <div class="workflow-desc">${escapeHtml(state.intent_audit?.summary || "Allowlist, symbol citations, and proposal invariants verified.")}</div>
        <div class="workflow-chips">${allowChips}</div>
        ${
          state.prefilter.acceptance_command
            ? `<div style="font-family:var(--font-mono);font-size:12px;color:var(--text-secondary)">Acceptance: <code>${escapeHtml(state.prefilter.acceptance_command)}</code></div>`
            : ""
        }
        <div class="workflow-actions">
          <button type="button" class="btn btn-emerald" id="btn-approve-plan" ${state.busy ? "disabled" : ""}>Approve &amp; Run on L1</button>
          <button type="button" class="btn btn-ghost" id="btn-reject-plan" ${state.busy ? "disabled" : ""}>Request Changes</button>
        </div>
      </div>
    `);
  }

  // Inline Thermal Workflow Card: L1 Escalation
  if (state?.phase === "Escalated" && state.escalation) {
    const facts = state.escalation.observed_facts
      .map((f) => `<li>${escapeHtml(f)}</li>`)
      .join("");
    items.push(`
      <div class="workflow-card escalated">
        <div class="workflow-head">
          <div class="workflow-title"><span class="phase-dot warn"></span>L1 Escalation — Premise Conflict</div>
        </div>
        <div class="workflow-desc"><strong>Conflict:</strong> ${escapeHtml(state.escalation.conflict_point)}</div>
        <div class="workflow-desc"><strong>Blocker:</strong> ${escapeHtml(state.escalation.blocker)}</div>
        ${facts ? `<ul class="md-ul" style="margin:2px 0;color:var(--text-secondary)">${facts}</ul>` : ""}
        <div class="workflow-actions">
          <button type="button" class="btn btn-amber" id="btn-escalate-l2" ${state.busy ? "disabled" : ""}>Escalate to Tier L2</button>
          ${
            state.can_rollback
              ? `<button type="button" class="btn btn-danger" id="btn-rollback" ${state.busy ? "disabled" : ""}>Rollback Git</button>`
              : ""
          }
        </div>
      </div>
    `);
  }

  // Inline Completion Card + Post-Execution Delivery Report
  if (state?.phase === "Completed") {
    if (state.delivery_report) {
      items.push(renderDeliveryReportCard(state.delivery_report));
    }
    items.push(`
      <div class="workflow-card completed">
        <div class="workflow-head">
          <div class="workflow-title"><span class="phase-dot success"></span>Run Completed</div>
          <div style="display:flex;gap:6px">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-open-diff-drawer">Inspect Diff</button>
            ${
              state.can_rollback
                ? `<button type="button" class="btn btn-danger btn-sm" id="btn-rollback-done">Rollback</button>`
                : ""
            }
          </div>
        </div>
        <div class="workflow-desc">${escapeHtml(state.status_message || "Acceptance command passed with exit code 0.")}</div>
      </div>
    `);
  }

  return items.join("");
}

export function renderMainStage(params: {
  sidebarCollapsed: boolean;
  inspectorOpen: boolean;
  stageMode: StageMode;
  layoutMode: LayoutMode;
  activeTier: "L1" | "L2";
  state: SessionState | null;
  config: MaskedUserConfig | null;
  events: EventRecord[];
  streaming: StreamingOverlay;
  composerText: string;
  popoverItems: PopoverOption[];
  popoverIndex: number;
  connected: boolean;
  isTrial: boolean;
  webGpuStatus?: WebGpuStatus | null;
  localEngineStatus?: LocalEngineStatus | null;
  sandboxInfo?: SandboxInfoReply | null;
  detectedSecret?: DetectedSecret | null;
  authorizedSecretCount?: number;
}): string {
  const {
    sidebarCollapsed,
    inspectorOpen,
    stageMode,
    layoutMode,
    activeTier,
    state,
    config,
    events,
    streaming,
    composerText,
    popoverItems,
    popoverIndex,
    connected,
    isTrial,
    webGpuStatus,
    localEngineStatus,
    sandboxInfo,
    detectedSecret,
    authorizedSecretCount = 0,
  } = params;

  const phase = state?.phase ?? "Idle";
  const busy = state?.busy ?? false;
  const phaseDotCls = busy
    ? "running"
    : phase === "Completed"
      ? "success"
      : phase === "Escalated" || phase === "IntentAudit"
        ? "warn"
        : phase === "Halted"
          ? "error"
          : "";

  const hasKey = Boolean(config?.l2?.has_api_key || config?.l1?.has_api_key || config?.intent?.has_api_key);

  const intentHtml = renderIntentStream({
    state,
    config,
    streaming,
    hasKey,
    isTrial,
    webGpuStatus,
    localEngineStatus,
  });
  const execHtml = renderExecutionStream({ state, events, streaming });

  let stageBodyHtml = "";
  if (layoutMode === "single") {
    stageBodyHtml = `
      <div class="pane-surface">
        <div class="feed-scroll" id="main-feed-scroll">
          <div class="feed-inner">${stageMode === "intent" ? intentHtml : execHtml}</div>
        </div>
      </div>
    `;
  } else if (layoutMode === "split") {
    stageBodyHtml = `
      <div class="pane-surface">
        <div class="pane-subhead"><span>Intent · Chat &amp; Proposal</span></div>
        <div class="feed-scroll" id="intent-feed-scroll"><div class="feed-inner">${intentHtml}</div></div>
      </div>
      <div class="pane-surface">
        <div class="pane-subhead"><span>Execution · Plan &amp; Run</span></div>
        <div class="feed-scroll" id="exec-feed-scroll"><div class="feed-inner">${execHtml}</div></div>
      </div>
    `;
  } else {
    // Drawer layout: Intent primary + Execution slide-over overlay
    stageBodyHtml = `
      <div class="pane-surface">
        <div class="feed-scroll" id="intent-feed-scroll"><div class="feed-inner">${intentHtml}</div></div>
      </div>
      <div class="pane-surface pane-exec-overlay">
        <div class="pane-subhead">
          <span>Execution Slide-Over</span>
          <button type="button" class="icon-btn" data-layout-mode="single" title="Close overlay">✕</button>
        </div>
        <div class="feed-scroll" id="exec-feed-scroll"><div class="feed-inner">${execHtml}</div></div>
      </div>
    `;
  }

  const popoverHtml =
    popoverItems.length > 0
      ? `<div class="composer-popover" id="composer-popover">${popoverItems
          .map(
            (it, idx) =>
              `<button type="button" class="popover-item ${idx === popoverIndex ? "active" : ""}" data-pop-idx="${idx}">` +
              `<span class="popover-cmd">${escapeHtml(it.label)}</span>` +
              `<span class="popover-desc">${escapeHtml(it.desc)}</span></button>`
          )
          .join("")}</div>`
      : "";

  const l1Model = config?.l1?.model || "L1";
  const l2Model = config?.l2?.model || "L2";
  const activeModel = activeTier === "L1" ? l1Model : l2Model;
  const totalTok = (state?.telemetry?.tokens_in ?? 0) + (state?.telemetry?.tokens_out ?? 0);
  const tokLabel = totalTok >= 1000 ? `${(totalTok / 1000).toFixed(1)}k tok` : `${totalTok} tok`;

  const sbLevel = sandboxInfo?.capabilities?.level ?? config?.sandbox?.level ?? "partial";
  const sbMode = sandboxInfo?.mode ?? config?.permissions?.execution_mode ?? "workspace-write";
  const sbStrict = sandboxInfo?.strict_mode ?? Boolean(config?.permissions?.strict_mode);
  const sbBackend = sandboxInfo?.capabilities?.backend ?? config?.sandbox?.backend ?? "";
  const sbTooltip =
    `${sbMode}${sbStrict ? " · strict" : ""} · OS isolation: ${sbLevel}` +
    (sbBackend ? ` (${sbBackend})` : "") +
    (sandboxInfo?.capabilities?.detail ? ` — ${sandboxInfo.capabilities.detail}` : "");

  const pasteGuardHtml = detectedSecret
    ? `<div class="paste-guard-banner" id="paste-guard-banner">
        <div class="paste-guard-text">
          <strong>Secret detected</strong> (<code>${escapeHtml(detectedSecret.maskedPreview)}</code>) — keep it out of chat &amp; logs by moving it to <strong>Keys</strong> as <code>$${escapeHtml(detectedSecret.suggestedName)}</code>.
        </div>
        <div class="paste-guard-actions">
          <button type="button" class="btn btn-emerald btn-sm" id="btn-paste-guard-move">Move to Keys &amp; Replace</button>
          <button type="button" class="btn btn-ghost btn-sm" id="btn-paste-guard-dismiss">Dismiss</button>
        </div>
      </div>`
    : "";

  return `
    <main class="main-stage">
      <header class="topbar">
        <div class="topbar-left">
          ${
            sidebarCollapsed
              ? `<button type="button" class="icon-btn" id="btn-expand-sidebar" title="Open Sidebar (Ctrl+B)">◧</button>`
              : ""
          }
          <div class="segmented" role="tablist" aria-label="Stage Mode">
            <button type="button" class="seg-btn ${stageMode === "intent" ? "active" : ""}" data-stage-mode="intent">Intent</button>
            <button type="button" class="seg-btn ${stageMode === "execution" ? "active" : ""}" data-stage-mode="execution">Execution</button>
          </div>
          <span class="phase-badge">
            <span class="phase-dot ${phaseDotCls}"></span>
            <span>${escapeHtml(busy ? (state?.status_message || phase) : phase)}</span>
          </span>
        </div>

        <div class="topbar-right">
          <button
            type="button"
            class="sandbox-pill ${escapeHtml(sbLevel)}"
            id="btn-topbar-sandbox"
            title="${escapeHtml(sbTooltip)}"
          >
            <span class="phase-dot ${sbLevel === "full" ? "success" : sbLevel === "partial" ? "warn" : "error"}"></span>
            <span>${escapeHtml(sbMode)}${sbStrict ? " · strict" : ""} · ${escapeHtml(sbLevel)}</span>
          </button>
          <button
            type="button"
            class="pill-btn"
            id="btn-topbar-templates"
            title="Intent & Guarantee Templates"
          >
            📋 Templates
          </button>
          <button
            type="button"
            class="pill-btn"
            id="btn-topbar-keys"
            title="Keys & Secret Vault"
          >
            🔑 Keys${authorizedSecretCount > 0 ? ` (${authorizedSecretCount})` : ""}
          </button>
          ${
            isTrial
              ? localEngineStatus?.connected
                ? `<button type="button" class="trial-pill local-connected" id="btn-topbar-engine" title="Connected to local thermal-core"><span class="phase-dot success"></span>Local Engine</button>`
                : webGpuStatus?.state === "ready"
                  ? `<button type="button" class="trial-pill webgpu-ready" id="btn-topbar-engine" title="On-device WebGPU ready"><span class="phase-dot success"></span>WebGPU Ready</button>
                     <a class="pill-btn" href="https://github.com/DwwLSM/thermal/releases" target="_blank" rel="noopener">Desktop</a>`
                  : `<button type="button" class="trial-pill" id="btn-topbar-engine" title="Configure WebGPU, External API, or Local Engine">Web Workbench</button>
                     <a class="pill-btn" href="https://github.com/DwwLSM/thermal/releases" target="_blank" rel="noopener">Desktop</a>`
              : ""
          }
          <div class="segmented" title="Layout Mode">
            <button type="button" class="seg-btn ${layoutMode === "single" ? "active" : ""}" data-layout-mode="single" title="Single Pane">Single</button>
            <button type="button" class="seg-btn ${layoutMode === "split" ? "active" : ""}" data-layout-mode="split" title="Split View">Split</button>
            <button type="button" class="seg-btn ${layoutMode === "drawer" ? "active" : ""}" data-layout-mode="drawer" title="Slide-Over Drawer">Drawer</button>
          </div>
          <button type="button" class="pill-btn ${inspectorOpen ? "active" : ""}" id="btn-toggle-inspector" title="Inspector Drawer (Ctrl+I)">
            Inspector
          </button>
        </div>
      </header>

      <div class="stage-body layout-${layoutMode}">
        ${stageBodyHtml}
      </div>

      <div class="composer-wrap">
        ${pasteGuardHtml}
        <div class="composer-box">
          ${popoverHtml}
          <textarea
            class="composer-input"
            id="composer-input"
            rows="1"
            placeholder="Message Thermal… type @ to mention a file or / for commands"
          >${escapeHtml(composerText)}</textarea>
          <div class="composer-bar">
            <div class="composer-left">
              <select class="tier-select" id="composer-tier-select" title="Active Model Tier">
                <option value="L2" ${activeTier === "L2" ? "selected" : ""}>L2 · ${escapeHtml(l2Model)}</option>
                <option value="L1" ${activeTier === "L1" ? "selected" : ""}>L1 · ${escapeHtml(l1Model)}</option>
              </select>
              <button type="button" class="pill-btn" id="btn-draft-proposal" style="padding:4px 9px;font-size:11.5px" ${busy ? "disabled" : ""} title="Synthesize proposal.md from chat">Draft Proposal</button>
            </div>
            <div class="composer-right">
              ${
                busy
                  ? `<button type="button" class="send-btn stop" id="btn-stop-run" title="Stop">■</button>`
                  : `<button type="button" class="send-btn" id="btn-send-msg" title="Send (Enter)">↑</button>`
              }
            </div>
          </div>
        </div>
      </div>

      <footer class="footer-bar">
        <div class="footer-group">
          <span><span class="conn-dot ${connected ? "" : "offline"}"></span> ${
            isTrial && localEngineStatus?.connected
              ? `Local Engine (${escapeHtml(localEngineStatus.url)})`
              : connected
                ? "Connected"
                : "Reconnecting"
          }</span>
          <span>${escapeHtml(activeTier)} · ${escapeHtml(activeModel)}</span>
          ${
            isTrial && webGpuStatus?.state === "loading"
              ? `<span style="color:var(--accent)">WebGPU loading ${Math.round(webGpuStatus.progress * 100)}%…</span>`
              : ""
          }
        </div>
        <div class="footer-group">
          ${totalTok > 0 ? `<span>${tokLabel}</span>` : ""}
          <span>Ctrl+K Palette</span>
        </div>
      </footer>
    </main>
  `;
}
