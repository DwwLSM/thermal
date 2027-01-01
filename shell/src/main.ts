import "./styles.css";
import { ThermalApiClient } from "./client";
import type { EventRecord, LayoutMode, SessionState, StreamKind } from "./types";

const DEFAULT_PROPOSAL = `# Proposal

## Objective
Fix add(a, b) in \`src/calc.py\` so \`python tests/test_calc.py\` exits with code 0.

## Invariants
- Keep \`add(a: int, b: int) -> int\` signature unchanged.

## Non-Goals
- Do not modify \`proposal.md\`.
`;

const AUTO_EXPAND_EVENTS = new Set([
  "prefilter_rejected",
  "intent_audit_rejected",
  "tool_blocked",
  "escalated",
  "circuit_breaker_halt",
]);

interface PaletteAction {
  id: string;
  label: string;
  shortcut?: string;
  run: () => void | Promise<void>;
}

interface UiState {
  connected: boolean;
  busy: boolean;
  errorBanner: string;
  layoutMode: LayoutMode;
  focusedStream: StreamKind;
  drawerOpen: boolean;
  conflictDemo: boolean;
  paletteOpen: boolean;
  paletteQuery: string;
  proposalDraft: string;
  session: SessionState | null;
  events: EventRecord[];
  expandedSeqs: Set<number>;
}

const api = new ThermalApiClient("");

const state: UiState = {
  connected: false,
  busy: false,
  errorBanner: "",
  layoutMode: "single",
  focusedStream: "intent",
  drawerOpen: false,
  conflictDemo: false,
  paletteOpen: false,
  paletteQuery: "",
  proposalDraft: DEFAULT_PROPOSAL,
  session: null,
  events: [],
  expandedSeqs: new Set<number>(),
};

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getPrimaryAction(): { label: string; run: () => Promise<void> } {
  const phase = state.session?.phase ?? "Idle";
  if (phase === "IntentAudit") {
    return {
      label: "Approve Plan",
      run: async () => {
        await runApiCall(() => api.approvePlan());
        if (state.layoutMode === "single") {
          state.focusedStream = "execution";
        }
      },
    };
  }
  if (phase === "Escalated") {
    return {
      label: "Escalate to L2",
      run: async () => {
        await runApiCall(() => api.escalateToL2());
      },
    };
  }
  if (phase === "Halted" && state.session?.can_rollback) {
    return {
      label: "Rollback",
      run: async () => {
        await runApiCall(() => api.rollback());
      },
    };
  }
  return {
    label: "Push Proposal",
    run: async () => {
      state.events = [];
      state.expandedSeqs.clear();
      await runApiCall(() => api.pushProposal(state.proposalDraft, state.conflictDemo));
    },
  };
}

async function runApiCall(fn: () => Promise<{ ok: boolean; error?: string; state?: SessionState }>): Promise<void> {
  state.busy = true;
  state.errorBanner = "";
  render();
  try {
    const reply = await fn();
    if (reply.state) {
      state.session = reply.state;
    }
    if (!reply.ok && reply.error) {
      state.errorBanner = reply.error;
    }
  } catch (err) {
    state.errorBanner = err instanceof Error ? err.message : "Failed to reach thermal-core on 127.0.0.1";
  } finally {
    state.busy = false;
    render();
  }
}

function getPaletteActions(): PaletteAction[] {
  return [
    {
      id: "layout-single",
      label: "Layout: Single-Pane Focus",
      shortcut: "1",
      run: () => {
        state.layoutMode = "single";
        state.drawerOpen = false;
      },
    },
    {
      id: "layout-split",
      label: "Layout: Split View (Intent + Execution)",
      shortcut: "2",
      run: () => {
        state.layoutMode = "split";
        state.drawerOpen = false;
      },
    },
    {
      id: "layout-drawer",
      label: "Layout: Focus + Slide-Over Drawer",
      shortcut: "3",
      run: () => {
        state.layoutMode = "drawer";
        state.drawerOpen = true;
      },
    },
    {
      id: "switch-stream",
      label: `Focus ${state.focusedStream === "intent" ? "Execution" : "Intent"} Stream`,
      shortcut: "Tab",
      run: () => {
        state.focusedStream = state.focusedStream === "intent" ? "execution" : "intent";
      },
    },
    {
      id: "toggle-drawer",
      label: state.drawerOpen ? "Close Slide-Over Drawer" : "Open Slide-Over Drawer",
      run: () => {
        state.layoutMode = "drawer";
        state.drawerOpen = !state.drawerOpen;
      },
    },
    {
      id: "toggle-conflict",
      label: `Conflict Interception Demo: ${state.conflictDemo ? "ON" : "OFF"}`,
      run: () => {
        state.conflictDemo = !state.conflictDemo;
      },
    },
    {
      id: "verify-plan",
      label: "Re-Verify plan.md (PreFilter + Intent Audit)",
      run: async () => {
        await runApiCall(() => api.verifyPlan(state.session?.plan_md));
      },
    },
    {
      id: "reject-plan",
      label: "Reject Plan (Return to Planning)",
      run: async () => {
        await runApiCall(() => api.rejectPlan("Rejected via command palette"));
      },
    },
    {
      id: "rollback",
      label: "Rollback Workspace to Git Baseline",
      run: async () => {
        await runApiCall(() => api.rollback());
      },
    },
    {
      id: "collapse-all",
      label: "Collapse All Execution Details",
      run: () => {
        state.expandedSeqs.clear();
      },
    },
  ];
}

function renderEventList(stream: StreamKind): string {
  const filtered = state.events.filter((ev) => ev.stream === stream);
  if (filtered.length === 0) {
    return `<div class="empty-note">No ${stream} stream events recorded yet.</div>`;
  }
  return filtered
    .map((ev) => {
      const isAlert =
        ev.type === "prefilter_rejected" ||
        ev.type === "intent_audit_rejected" ||
        ev.type === "tool_blocked" ||
        ev.type === "circuit_breaker_halt";
      const isWarn = ev.type === "escalated";
      const isOpen = state.expandedSeqs.has(ev.seq);
      const cls = isAlert ? "event-item alert" : isWarn ? "event-item warn" : "event-item";
      return `
        <details class="${cls}" data-seq="${ev.seq}" ${isOpen ? "open" : ""}>
          <summary class="event-summary">
            <span>#${ev.seq} ${escapeHtml(ev.type)}</span>
            <span class="pill">${escapeHtml(ev.phase)}${ev.tier ? ` · ${escapeHtml(ev.tier)}` : ""}</span>
          </summary>
          <pre class="event-payload">${escapeHtml(JSON.stringify(ev.payload, null, 2))}</pre>
        </details>
      `;
    })
    .join("");
}

function renderIntentSurface(extraClass = ""): string {
  const pf = state.session?.prefilter;
  const audit = state.session?.intent_audit;
  return `
    <section class="surface ${extraClass}" aria-label="Intent Stream">
      <div class="surface-header">
        <span>Intent Stream · proposal.md &amp; Audit</span>
        <span>${state.conflictDemo ? "Conflict Demo ON" : "Standard Flow"}</span>
      </div>
      <div class="surface-body">
        <div class="card">
          <div class="card-title">
            <span>proposal.md (Intent Authority)</span>
            <span class="pill">Read/Write</span>
          </div>
          <textarea id="proposal-editor" class="editor">${escapeHtml(state.proposalDraft)}</textarea>
        </div>

        ${
          pf
            ? `<div class="card">
                <div class="card-title">
                  <span>Bidirectional Verification Gate</span>
                  <span class="pill ${pf.passed && audit?.approved ? "ok" : "danger"}">
                    ${pf.passed ? (audit?.approved ? "VERIFIED" : "AUDIT REJECTED") : "PREFILTER REJECTED"}
                  </span>
                </div>
                <div class="telemetry-row">
                  <span>allowlist: ${escapeHtml(pf.allowlist.join(", ") || "none")}</span>
                  <span>acceptance: ${escapeHtml(pf.acceptance_command || "none")}</span>
                </div>
                ${
                  pf.errors.length > 0
                    ? `<pre class="event-payload">${escapeHtml(pf.errors.join("\n"))}</pre>`
                    : ""
                }
              </div>`
            : ""
        }

        ${renderEventList("intent")}
      </div>
    </section>
  `;
}

function renderExecutionSurface(extraClass = ""): string {
  const tel = state.session?.telemetry;
  const esc = state.session?.escalation;
  return `
    <section class="surface ${extraClass}" aria-label="Execution Stream">
      <div class="surface-header">
        <span>Execution Stream · JSONL Trace</span>
        <span>${escapeHtml(state.session?.run_id || "idle")}</span>
      </div>
      <div class="surface-body">
        ${
          tel
            ? `<div class="card">
                <div class="card-title">
                  <span>Derived JSONL Telemetry</span>
                  <span class="pill ${tel.exit_code === 0 ? "ok" : ""}">exit=${tel.exit_code}</span>
                </div>
                <div class="telemetry-row">
                  <span>tier=${escapeHtml(tel.tier)}</span>
                  <span>events=${tel.event_count}</span>
                  <span>rejections=${tel.rejections}</span>
                  <span>escalations=${tel.escalations}</span>
                  <span>tokens=${tel.tokens_in}/${tel.tokens_out}</span>
                </div>
              </div>`
            : ""
        }

        ${
          esc
            ? `<div class="card" style="border-color: rgba(245, 185, 66, 0.55)">
                <div class="card-title">
                  <span>L1 Escalation Report</span>
                  <span class="pill warn">Escalated</span>
                </div>
                <pre class="event-payload">${escapeHtml(JSON.stringify(esc, null, 2))}</pre>
              </div>`
            : ""
        }

        ${renderEventList("execution")}
      </div>
    </section>
  `;
}

function renderPalette(): string {
  if (!state.paletteOpen) return "";
  const q = state.paletteQuery.trim().toLowerCase();
  const actions = getPaletteActions().filter(
    (a) => q.length === 0 || a.label.toLowerCase().includes(q)
  );
  return `
    <div id="palette-backdrop" class="palette-backdrop">
      <div class="palette" role="dialog" aria-label="Command Palette">
        <input
          id="palette-input"
          class="palette-input"
          type="text"
          placeholder="Type a command (layout, verify, reject, rollback, demo)..."
          value="${escapeHtml(state.paletteQuery)}"
        />
        <div class="palette-list">
          ${actions
            .map(
              (a) => `
              <button class="palette-item" data-action-id="${a.id}">
                <span>${escapeHtml(a.label)}</span>
                ${a.shortcut ? `<span class="palette-shortcut">${escapeHtml(a.shortcut)}</span>` : ""}
              </button>
            `
            )
            .join("")}
        </div>
      </div>
    </div>
  `;
}

function render(): void {
  const root = document.getElementById("app");
  if (!root) return;

  const phase = state.session?.phase ?? "Idle";
  const phaseClass =
    phase === "Completed"
      ? "ok"
      : phase === "Escalated"
        ? "warn"
        : phase === "Halted"
          ? "danger"
          : "";

  const primary = getPrimaryAction();

  let workspaceHtml = "";
  if (state.layoutMode === "split") {
    workspaceHtml = `${renderIntentSurface()}${renderExecutionSurface()}`;
  } else if (state.layoutMode === "drawer") {
    const mainIsIntent = state.focusedStream === "intent";
    const mainHtml = mainIsIntent
      ? renderIntentSurface("surface-main")
      : renderExecutionSurface("surface-main");
    const drawerHtml = state.drawerOpen
      ? mainIsIntent
        ? renderExecutionSurface("surface-drawer")
        : renderIntentSurface("surface-drawer")
      : "";
    workspaceHtml = `${mainHtml}${drawerHtml}`;
  } else {
    workspaceHtml =
      state.focusedStream === "intent" ? renderIntentSurface() : renderExecutionSurface();
  }

  root.innerHTML = `
    <header class="topbar">
      <div class="brand-group">
        <span class="brand">Thermal</span>
        <span class="pill ${phaseClass}">${escapeHtml(phase)}</span>
        <span class="pill ${state.connected ? "ok" : ""}">${state.connected ? "SSE Live" : "Offline"}</span>
      </div>
      <div class="topbar-right">
        <button id="palette-trigger" class="kbd-hint" title="Command Palette">⌘K / Ctrl+K</button>
        <button id="primary-action" class="primary-btn" ${state.busy ? "disabled" : ""}>
          ${escapeHtml(state.busy ? "Working..." : primary.label)}
        </button>
      </div>
    </header>
    ${state.errorBanner ? `<div class="banner-error">${escapeHtml(state.errorBanner)}</div>` : ""}
    <main class="workspace layout-${state.layoutMode}">
      ${workspaceHtml}
    </main>
    ${renderPalette()}
  `;

  bindDomEvents(primary.run);
}

function bindDomEvents(runPrimary: () => Promise<void>): void {
  const editor = document.getElementById("proposal-editor") as HTMLTextAreaElement | null;
  if (editor) {
    editor.addEventListener("input", () => {
      state.proposalDraft = editor.value;
    });
  }

  document.getElementById("primary-action")?.addEventListener("click", () => {
    void runPrimary();
  });

  document.getElementById("palette-trigger")?.addEventListener("click", () => {
    state.paletteOpen = true;
    state.paletteQuery = "";
    render();
    (document.getElementById("palette-input") as HTMLInputElement | null)?.focus();
  });

  document.querySelectorAll<HTMLDetailsElement>("details[data-seq]").forEach((el) => {
    el.addEventListener("toggle", () => {
      const seq = Number(el.dataset.seq);
      if (el.open) {
        state.expandedSeqs.add(seq);
      } else {
        state.expandedSeqs.delete(seq);
      }
    });
  });

  const backdrop = document.getElementById("palette-backdrop");
  if (backdrop) {
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) {
        state.paletteOpen = false;
        render();
      }
    });
  }

  const paletteInput = document.getElementById("palette-input") as HTMLInputElement | null;
  if (paletteInput) {
    paletteInput.focus();
    paletteInput.setSelectionRange(paletteInput.value.length, paletteInput.value.length);
    paletteInput.addEventListener("input", () => {
      state.paletteQuery = paletteInput.value;
      render();
    });
  }

  document.querySelectorAll<HTMLButtonElement>("[data-action-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.actionId;
      const action = getPaletteActions().find((a) => a.id === id);
      state.paletteOpen = false;
      state.paletteQuery = "";
      if (action) {
        void Promise.resolve(action.run()).then(() => render());
      } else {
        render();
      }
    });
  });
}

window.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    state.paletteOpen = !state.paletteOpen;
    state.paletteQuery = "";
    render();
    return;
  }
  if (ev.key === "Escape" && state.paletteOpen) {
    state.paletteOpen = false;
    render();
    return;
  }
  const tag = (ev.target as HTMLElement | null)?.tagName;
  if (tag === "TEXTAREA" || tag === "INPUT") return;

  if (ev.key === "1") {
    state.layoutMode = "single";
    state.drawerOpen = false;
    render();
  } else if (ev.key === "2") {
    state.layoutMode = "split";
    state.drawerOpen = false;
    render();
  } else if (ev.key === "3") {
    state.layoutMode = "drawer";
    state.drawerOpen = true;
    render();
  }
});

async function bootstrap(): Promise<void> {
  render();
  try {
    const initial = await api.getState();
    if (initial) {
      state.session = initial;
      if (initial.proposal_md) {
        state.proposalDraft = initial.proposal_md;
      }
    }
  } catch {
    // Bridge may start after shell; SSE reconnects automatically.
  }

  api.connectEvents(
    (ev) => {
      if (!state.events.some((existing) => existing.seq === ev.seq && existing.run_id === ev.run_id)) {
        state.events.push(ev);
        if (AUTO_EXPAND_EVENTS.has(ev.type)) {
          state.expandedSeqs.add(ev.seq);
        }
        render();
      }
    },
    (connected) => {
      state.connected = connected;
      render();
    }
  );
  render();
}

void bootstrap();
