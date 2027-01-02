import "./styles.css";

import { createBackend, type ThermalBackend } from "./client";
import { type InspectorState, renderInspectorDrawer } from "./components/inspector";
import { renderKeysModal } from "./components/keys";
import { type PaletteCommand, renderCommandPalette } from "./components/palette";
import {
  buildSettingsDraft,
  PROVIDER_PRESETS,
  renderSettingsModal,
  type SettingsDraft,
  type SettingsTab,
} from "./components/settings";
import { renderSidebar } from "./components/sidebar";
import {
  type PopoverOption,
  renderMainStage,
  type StreamingOverlay,
} from "./components/stage";
import { renderTemplatesModal, type TemplateModalDraft } from "./components/templates";
import { type DetectedSecret, detectSecretInText } from "./secret_patterns";
import type {
  ConfigTestReply,
  EventRecord,
  ExecutionMode,
  InspectorTab,
  IntentTemplate,
  LayoutMode,
  LocalEngineStatus,
  MaskedUserConfig,
  PhpPreviewStatus,
  SandboxInfoReply,
  SecretMetadata,
  SessionState,
  SessionSummary,
  StageMode,
  TemplateRuntimeKind,
  WebGpuStatus,
} from "./types";

const isTrialMode = import.meta.env.VITE_THERMAL_MODE === "trial";

const SLASH_COMMANDS: PopoverOption[] = [
  { label: "/proposal", desc: "Synthesize proposal.md from chat", insert: "/proposal", isCommand: true },
  { label: "/templates", desc: "Open Intent & Guarantee Templates", insert: "/templates", isCommand: true },
  { label: "/push", desc: "Send proposal.md to Execution stage", insert: "/push", isCommand: true },
  { label: "/approve", desc: "Approve verified plan and run L1", insert: "/approve", isCommand: true },
  { label: "/rollback", desc: "Rollback workspace to Git snapshot", insert: "/rollback", isCommand: true },
  { label: "/new", desc: "Start a new session", insert: "/new", isCommand: true },
  { label: "/files", desc: "Open Files & Git Diff drawer", insert: "/files", isCommand: true },
  { label: "/docs", desc: "Open proposal.md / plan.md drawer", insert: "/docs", isCommand: true },
  { label: "/trajectory", desc: "Open Trajectory & Telemetry drawer", insert: "/trajectory", isCommand: true },
  { label: "/keys", desc: "Open Keys & Secret Vault", insert: "/keys", isCommand: true },
  { label: "/settings", desc: "Open Model & Provider settings", insert: "/settings", isCommand: true },
];

class ThermalWorkbenchApp {
  private api!: ThermalBackend;
  private readonly root: HTMLElement;

  // Core data
  private state: SessionState | null = null;
  private config: MaskedUserConfig | null = null;
  private sessions: SessionSummary[] = [];
  private events: EventRecord[] = [];
  private connected = false;

  // Online web build state (WebGPU, Thermal-Q4 & Local Engine Bridge)
  private webGpuStatus: WebGpuStatus | null = null;
  private thermalQ4Status: WebGpuStatus | null = null;
  private phpPreviewStatus: PhpPreviewStatus | null = null;
  private phpPreviewOverlayActive = false;
  private localEngineStatus: LocalEngineStatus | null = null;
  private localEngineUrlDraft = "http://127.0.0.1:7788";
  private localEngineConnecting = false;
  private lastGpuRenderMs = 0;

  // Layout & UI state
  private sidebarCollapsed = false;
  private stageMode: StageMode = "intent";
  private layoutMode: LayoutMode = "single";
  private activeTier: "L1" | "L2" = "L2";
  private composerText = "";
  private flatWorkspaceFiles: string[] = [];
  private popoverItems: PopoverOption[] = [];
  private popoverIndex = 0;

  // Streaming deltas
  private streaming: StreamingOverlay = {
    intentText: "",
    intentReasoning: "",
    execText: "",
    execReasoning: "",
  };

  // Right collapsible inspector drawer (hidden by default)
  private insp: InspectorState = {
    open: false,
    tab: "files",
    treeByPath: {},
    expandedDirs: new Set<string>(),
    selectedFile: null,
    selectedFileContent: "",
    selectedFileBinary: false,
    selectedFileTruncated: false,
    showGitDiff: false,
    gitInfo: null,
    activeDoc: "proposal",
    editingDoc: false,
    docDraft: "",
  };

  // Settings modal state
  private settingsOpen = false;
  private settingsTab: SettingsTab = "models";
  private settingsDraft: SettingsDraft | null = null;
  private settingsTesting = false;
  private settingsSaving = false;
  private testResult: ConfigTestReply | null = null;

  // Keys / Secret Vault & Sandbox state
  private keysOpen = false;
  private secrets: SecretMetadata[] = [];
  private vaultBackend = "";
  private vaultSessionOnly = false;
  private keyDraftName = "";
  private keyDraftValue = "";
  private keyDraftEnabled = true;
  private keySaving = false;
  private sandboxInfo: SandboxInfoReply | null = null;
  private detectedSecret: DetectedSecret | null = null;
  private dismissedSecretValue = "";

  // Command palette state
  private paletteOpen = false;
  private paletteQuery = "";
  private paletteIndex = 0;

  // Intent & Guarantee Templates modal state
  private templatesOpen = false;
  private templates: IntentTemplate[] = [];
  private templatesDir = ".thermal/templates/";
  private tmplDraft: TemplateModalDraft = {
    mode: "browse",
    selectedSlug: "",
    paramValues: {},
    editSlug: "",
    editTitle: "",
    editTrack: "general",
    editRuntime: "none",
    editDescription: "",
    editBody: "",
    saving: false,
  };

  // Toast
  private toastText = "";
  private toastIsErr = false;
  private toastTimer: number | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    this.bindGlobalShortcuts();
    void this.bootstrap();
  }

  private showToast(msg: string, isErr = false): void {
    this.toastText = msg;
    this.toastIsErr = isErr;
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.toastText = "";
      this.updateToastDom();
    }, 3200);
    this.updateToastDom();
  }

  private updateToastDom(): void {
    const el = this.root.querySelector<HTMLElement>("#app-toast");
    if (!el) return;
    el.textContent = this.toastText;
    el.className = `toast ${this.toastText ? "" : "hidden"} ${this.toastIsErr ? "err" : ""}`;
  }

  private async bootstrap(): Promise<void> {
    this.render();
    try {
      this.api = await createBackend();
      if (this.api.getLocalEngineStatus) {
        this.localEngineStatus = this.api.getLocalEngineStatus();
        this.localEngineUrlDraft = this.localEngineStatus.url || "http://127.0.0.1:7788";
      }
      if (this.api.subscribeWebGpu) {
        this.api.subscribeWebGpu((st) => {
          const prevState = this.webGpuStatus?.state;
          this.webGpuStatus = st;
          const now = performance.now();
          if (prevState !== st.state || st.state !== "loading" || now - this.lastGpuRenderMs > 120) {
            this.lastGpuRenderMs = now;
            this.render();
          }
        });
      }
      if (this.api.subscribeThermalQ4) {
        this.api.subscribeThermalQ4((st) => {
          const prevState = this.thermalQ4Status?.state;
          this.thermalQ4Status = st;
          const now = performance.now();
          if (prevState !== st.state || st.state !== "loading" || now - this.lastGpuRenderMs > 120) {
            this.lastGpuRenderMs = now;
            this.render();
          }
        });
      }
      if (isTrialMode && this.api.subscribePhpPreview) {
        this.api.subscribePhpPreview((st) => {
          this.phpPreviewStatus = st;
          if (this.insp.open && this.insp.tab === "preview") {
            this.render();
          }
        });
        window.addEventListener("resize", () => this.syncPhpPreviewOverlay());
      }
      if (isTrialMode) {
        (window as unknown as Record<string, unknown>).__THERMAL_TRIAL_BACKEND__ = this.api;
      }
      await this.reloadAllFromBackend();
    } catch (err) {
      this.showToast(`Failed to connect to backend: ${String(err)}`, true);
    }

    if (this.api) {
      this.api.connectEvents(
        (ev) => this.handleSseEvent(ev),
        (conn) => {
          this.connected = conn;
          this.render();
        }
      );
    }
    this.render();
  }

  private async reloadAllFromBackend(): Promise<void> {
    const [cfgRes, state, sessRes, sbRes, secRes] = await Promise.all([
      this.api.getConfig(),
      this.api.getState(),
      this.api.listSessions(),
      this.api.getSandboxInfo().catch(() => null),
      this.api.listSecrets().catch(() => null),
    ]);
    if (cfgRes.ok && cfgRes.config) {
      this.config = cfgRes.config;
      this.activeTier = cfgRes.config.planner_tier;
    }
    if (sbRes && sbRes.ok) {
      this.sandboxInfo = sbRes;
    }
    if (secRes && secRes.ok) {
      this.secrets = secRes.secrets ?? [];
      this.vaultBackend = secRes.backend ?? "";
      this.vaultSessionOnly = Boolean(secRes.session_only);
    }
    if (state) {
      this.state = state;
    }
    if (sessRes.ok && sessRes.sessions) {
      this.sessions = sessRes.sessions;
    }
    if (this.state?.run_id) {
      const loaded = await this.api.loadSession(this.state.run_id);
      if (loaded.ok && loaded.events) {
        this.events = loaded.events;
      }
    }
    this.insp.treeByPath = {};
    this.insp.expandedDirs.clear();
    this.insp.selectedFile = null;
    await this.refreshWorkspaceTree("");
  }

  private async triggerLoadWebGpu(): Promise<void> {
    if (!this.api?.loadWebGpuModel) return;
    const prov = this.settingsDraft?.providers.find((p) => p.preset === "webgpu");
    const modelId = prov?.models[0] || this.webGpuStatus?.modelId || "Qwen3.5-4B-q4f16_1-MLC";
    this.showToast(`Loading ${modelId} on WebGPU…`);
    const st = await this.api.loadWebGpuModel(modelId);
    this.webGpuStatus = st;
    if (st.state === "ready") {
      this.showToast(`${st.modelId} ready on WebGPU!`);
    } else if (st.error) {
      this.showToast(st.error, true);
    }
    this.render();
  }

  private async triggerUnloadWebGpu(): Promise<void> {
    if (!this.api?.unloadWebGpuModel) return;
    this.webGpuStatus = await this.api.unloadWebGpuModel();
    this.showToast("Unloaded WebGPU model from GPU memory.");
    this.render();
  }

  private async triggerLoadThermalQ4(): Promise<void> {
    if (!this.api?.loadThermalQ4Model) return;
    const prov = this.settingsDraft?.providers.find((p) => p.preset === "thermal-q4");
    const baseUrl = prov?.base_url || "http://127.0.0.1:8791/packed-q4b";
    const modelId = prov?.models[0] || this.thermalQ4Status?.modelId || "Qwen4-35B-A3B-Q4B";
    this.showToast(`Loading Thermal-Q4 (${modelId}) on WebGPU…`);
    const st = await this.api.loadThermalQ4Model({ baseUrl, modelId });
    this.thermalQ4Status = st;
    if (st.state === "ready") {
      this.showToast(`Thermal-Q4 (${st.modelId}) ready on WebGPU!`);
    } else if (st.error) {
      this.showToast(st.error, true);
    }
    this.render();
  }

  private async triggerUnloadThermalQ4(): Promise<void> {
    if (!this.api?.unloadThermalQ4Model) return;
    this.thermalQ4Status = await this.api.unloadThermalQ4Model();
    this.showToast("Unloaded Thermal-Q4 from GPU memory.");
    this.render();
  }

  private async handleConnectLocalEngine(): Promise<void> {
    if (!this.api?.connectLocalEngine) return;
    const inp = this.root.querySelector<HTMLInputElement>("#local-engine-url");
    if (inp) this.localEngineUrlDraft = inp.value.trim() || "http://127.0.0.1:7788";
    this.localEngineConnecting = true;
    this.render();
    try {
      const st = await this.api.connectLocalEngine(this.localEngineUrlDraft);
      this.localEngineStatus = st;
      if (st.connected) {
        this.events = [];
        await this.reloadAllFromBackend();
        if (this.config) this.settingsDraft = buildSettingsDraft(this.config);
        this.showToast(`Connected to Local Engine (${st.url}) — native shell & Git unlocked.`);
      } else if (st.error) {
        this.showToast(st.error, true);
      }
    } finally {
      this.localEngineConnecting = false;
      this.render();
    }
  }

  private async handleDisconnectLocalEngine(): Promise<void> {
    if (!this.api?.disconnectLocalEngine) return;
    this.localEngineStatus = await this.api.disconnectLocalEngine();
    this.events = [];
    await this.reloadAllFromBackend();
    if (this.config) this.settingsDraft = buildSettingsDraft(this.config);
    this.showToast("Disconnected Local Engine — returned to in-browser workbench.");
    this.render();
  }

  private handleSseEvent(ev: EventRecord): void {
    if (ev.type === "intent_chat_delta") {
      if (!this.state?.busy) return;
      this.streaming.intentText += String(ev.payload.delta ?? "");
      this.render({ preserveScroll: false, autoScrollFeed: true });
      return;
    }
    if (ev.type === "intent_reasoning_delta") {
      if (!this.state?.busy) return;
      this.streaming.intentReasoning += String(ev.payload.delta ?? "");
      this.render({ preserveScroll: false, autoScrollFeed: true });
      return;
    }
    if (ev.type === "exec_text_delta") {
      if (!this.state?.busy) return;
      this.streaming.execText += String(ev.payload.delta ?? "");
      this.render({ preserveScroll: false, autoScrollFeed: true });
      return;
    }
    if (ev.type === "exec_reasoning_delta") {
      if (!this.state?.busy) return;
      this.streaming.execReasoning += String(ev.payload.delta ?? "");
      this.render({ preserveScroll: false, autoScrollFeed: true });
      return;
    }

    // Durable JSONL event — deduplicate by seq
    if (ev.seq > 0 && this.events.some((e) => e.seq === ev.seq && e.run_id === ev.run_id)) {
      return;
    }
    this.events.push(ev);

    if (ev.type === "intent_chat_turn" || ev.type === "intent_chat_error") {
      this.streaming.intentText = "";
      this.streaming.intentReasoning = "";
      void this.syncStateAndSessions();
      return;
    }
    if (ev.type === "llm_turn" || ev.type === "run_finished" || ev.type === "circuit_breaker_halt") {
      this.streaming.execText = "";
      this.streaming.execReasoning = "";
    }
    if (
      ev.type === "proposal_pushed" ||
      ev.type === "prefilter_passed" ||
      ev.type === "prefilter_rejected" ||
      ev.type === "intent_audit_approved" ||
      ev.type === "intent_audit_rejected" ||
      ev.type === "plan_approved" ||
      ev.type === "escalated" ||
      ev.type === "elevated_to_l2" ||
      ev.type === "delivery_report" ||
      ev.type === "template_saved" ||
      ev.type === "template_instantiated" ||
      ev.type === "run_finished" ||
      ev.type === "circuit_breaker_halt" ||
      ev.type === "session_meta" ||
      ev.type === "git_rollback"
    ) {
      void this.syncStateAndSessions();
      if (this.insp.open && this.insp.tab === "files") {
        void this.refreshWorkspaceGit();
      }
      return;
    }

    this.render({ autoScrollFeed: true });
  }

  private async syncStateAndSessions(): Promise<void> {
    const [st, sessRes] = await Promise.all([this.api.getState(), this.api.listSessions()]);
    if (st) {
      this.state = st;
      if (!st.busy) {
        this.streaming = { intentText: "", intentReasoning: "", execText: "", execReasoning: "" };
      }
    }
    if (isTrialMode && this.api.listFiles) {
      try {
        const files = await this.api.listFiles();
        this.flatWorkspaceFiles = files.map((f) => f.path);
      } catch {
        // Ignore VFS refresh errors
      }
    }
    if (sessRes.ok && sessRes.sessions) this.sessions = sessRes.sessions;
    this.render({ autoScrollFeed: true });
  }

  private isPhpRuntimeEnabled(): boolean {
    if (!isTrialMode) return false;
    if (this.state?.active_runtime === "php-preview") return true;
    if (this.flatWorkspaceFiles.some((p) => p.toLowerCase().endsWith(".php"))) return true;
    for (const entries of Object.values(this.insp.treeByPath)) {
      if (entries.some((e) => e.type === "file" && e.path.toLowerCase().endsWith(".php"))) {
        return true;
      }
    }
    const phpIntentRe =
      /\bphp\b|index\.php|\bphp\s+-l\b|\b(?:build|create|run|preview)\b[\s\S]{0,60}\b(?:php|web\s*app|website|sqlite\s+web)\b/i;
    if (this.state?.proposal_md && phpIntentRe.test(this.state.proposal_md)) return true;
    if (this.state?.intent_messages?.some((m) => phpIntentRe.test(m.content))) return true;
    return false;
  }

  private async refreshWorkspaceTree(dirPath: string): Promise<void> {
    const res = await this.api.getWorkspaceTree(dirPath);
    if (res.ok && res.entries) {
      this.insp.treeByPath[dirPath] = res.entries;
      if (dirPath === "") {
        this.flatWorkspaceFiles = res.entries.filter((e) => e.type === "file").map((e) => e.path);
      } else {
        const added = res.entries.filter((e) => e.type === "file").map((e) => e.path);
        this.flatWorkspaceFiles = Array.from(new Set([...this.flatWorkspaceFiles, ...added]));
      }
    }
  }

  private async refreshWorkspaceGit(): Promise<void> {
    const res = await this.api.getWorkspaceGit();
    if (res.ok) {
      this.insp.gitInfo = res;
    }
  }

  private async openWorkspaceFile(path: string): Promise<void> {
    const res = await this.api.getWorkspaceFile(path);
    if (!res.ok) {
      this.showToast(res.error ?? `Unable to read ${path}`, true);
      return;
    }
    this.insp.selectedFile = path;
    this.insp.selectedFileContent = res.content ?? "";
    this.insp.selectedFileBinary = Boolean(res.binary);
    this.insp.selectedFileTruncated = Boolean(res.truncated);
    this.insp.showGitDiff = false;
    this.render();
  }

  private openInspector(tab: InspectorTab, opts?: { doc?: "proposal" | "plan" | "report"; gitDiff?: boolean }): void {
    this.insp.open = true;
    this.insp.tab = tab;
    if (opts?.doc) {
      this.insp.activeDoc = opts.doc;
      this.insp.editingDoc = false;
    }
    if (opts?.gitDiff !== undefined) {
      this.insp.showGitDiff = opts.gitDiff;
    }
    if (tab === "files") {
      void this.refreshWorkspaceTree("").then(() => this.refreshWorkspaceGit()).then(() => this.render());
    }
    this.render();
  }

  private syncPhpPreviewOverlay(): void {
    if (!isTrialMode || !this.api?.positionPhpPreview) return;
    const enabled = this.isPhpRuntimeEnabled();
    const modalBlocking = this.settingsOpen || this.keysOpen || this.paletteOpen || this.templatesOpen;
    const hostEl =
      enabled && !modalBlocking && this.insp.open && this.insp.tab === "preview"
        ? this.root.querySelector<HTMLElement>("#php-preview-host")
        : null;
    if (!hostEl && !this.phpPreviewOverlayActive) {
      return;
    }
    this.phpPreviewOverlayActive = Boolean(hostEl);
    this.api.positionPhpPreview(hostEl);
  }

  private async openTemplates(prefillFromProposal = false): Promise<void> {
    this.settingsOpen = false;
    this.keysOpen = false;
    this.paletteOpen = false;
    this.templatesOpen = true;
    try {
      const res = await this.api.listTemplates();
      if (res.ok) {
        this.templates = res.templates ?? [];
        this.templatesDir = res.templates_dir ?? this.templatesDir;
      }
    } catch {
      // Keep cached templates
    }

    if (prefillFromProposal && this.state?.proposal_md?.trim()) {
      const raw = this.state.proposal_md.trim();
      const firstHeading = raw.split(/\r?\n/)[0]?.replace(/^#+\s*/, "").trim() || "Custom Proposal Template";
      const inferredRuntime: TemplateRuntimeKind = /\bphp\b|index\.php/i.test(raw) ? "php-preview" : "none";
      this.tmplDraft = {
        mode: "edit",
        selectedSlug: this.tmplDraft.selectedSlug,
        paramValues: {},
        editSlug: firstHeading.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48),
        editTitle: firstHeading,
        editTrack: inferredRuntime === "php-preview" ? "web-php" : "custom",
        editRuntime: inferredRuntime,
        editDescription: "Parameterized template saved from proposal.md",
        editBody: raw,
        saving: false,
      };
    } else {
      const chosen =
        this.templates.find((t) => t.slug === this.tmplDraft.selectedSlug) ?? this.templates[0] ?? null;
      this.tmplDraft.mode = "browse";
      this.tmplDraft.selectedSlug = chosen?.slug ?? "";
      this.tmplDraft.paramValues = {};
      if (chosen) {
        for (const p of chosen.params) {
          this.tmplDraft.paramValues[p.name] = p.default_value ?? "";
        }
      }
    }
    this.render();
  }

  private syncTemplateEditorInputs(): void {
    const t = this.root.querySelector<HTMLInputElement>("#tmpl-edit-title");
    const s = this.root.querySelector<HTMLInputElement>("#tmpl-edit-slug");
    const tr = this.root.querySelector<HTMLInputElement>("#tmpl-edit-track");
    const rt = this.root.querySelector<HTMLSelectElement>("#tmpl-edit-runtime");
    const d = this.root.querySelector<HTMLInputElement>("#tmpl-edit-desc");
    const b = this.root.querySelector<HTMLTextAreaElement>("#tmpl-edit-body");
    if (t) this.tmplDraft.editTitle = t.value;
    if (s) this.tmplDraft.editSlug = s.value;
    if (tr) this.tmplDraft.editTrack = tr.value;
    if (rt) this.tmplDraft.editRuntime = rt.value === "php-preview" ? "php-preview" : "none";
    if (d) this.tmplDraft.editDescription = d.value;
    if (b) this.tmplDraft.editBody = b.value;
  }

  private async handleSaveTemplate(): Promise<void> {
    this.syncTemplateEditorInputs();
    if (!this.tmplDraft.editBody.trim()) {
      this.showToast("Template markdown body cannot be empty.", true);
      return;
    }
    this.tmplDraft.saving = true;
    this.render();
    try {
      const res = await this.api.saveTemplate({
        slug: this.tmplDraft.editSlug.trim(),
        title: this.tmplDraft.editTitle.trim(),
        track: this.tmplDraft.editTrack.trim() || "general",
        runtime: this.tmplDraft.editRuntime,
        description: this.tmplDraft.editDescription.trim(),
        body: this.tmplDraft.editBody,
      });
      if (!res.ok) {
        this.showToast(res.error ?? "Failed to save template", true);
        return;
      }
      this.templates = res.templates ?? this.templates;
      const saved = res.template;
      this.tmplDraft.mode = "browse";
      if (saved) {
        this.tmplDraft.selectedSlug = saved.slug;
        this.tmplDraft.paramValues = {};
        for (const p of saved.params) {
          this.tmplDraft.paramValues[p.name] = p.default_value ?? "";
        }
      }
      this.showToast(`Saved template '${saved?.title ?? this.tmplDraft.editSlug}'.`);
    } finally {
      this.tmplDraft.saving = false;
      this.render();
    }
  }

  private async handleApplyTemplate(pushAfter: boolean): Promise<void> {
    const selected = this.templates.find((t) => t.slug === this.tmplDraft.selectedSlug);
    if (!selected) return;
    this.root.querySelectorAll<HTMLInputElement>("[data-tmpl-param]").forEach((inp) => {
      const k = inp.dataset.tmplParam;
      if (k) this.tmplDraft.paramValues[k] = inp.value;
    });
    const res = await this.api.instantiateTemplate(selected.slug, this.tmplDraft.paramValues);
    if (!res.ok) {
      this.showToast(res.error ?? "Failed to instantiate template", true);
      return;
    }
    if (res.state) this.state = res.state;
    this.templatesOpen = false;
    this.showToast(`Applied template '${selected.title}' to proposal.md.`);
    this.render({ autoScrollFeed: true });
    if (pushAfter) {
      await this.handlePushProposal();
    }
  }

  private openSettings(tab: SettingsTab = "models"): void {
    if (this.config) {
      this.settingsDraft = buildSettingsDraft(this.config);
    }
    this.settingsTab = tab;
    this.testResult = null;
    this.keysOpen = false;
    this.settingsOpen = true;
    this.render();
  }

  private async openKeys(prefillName = ""): Promise<void> {
    this.settingsOpen = false;
    this.keysOpen = true;
    if (prefillName) this.keyDraftName = prefillName;
    try {
      const res = await this.api.listSecrets();
      if (res.ok) {
        this.secrets = res.secrets ?? [];
        this.vaultBackend = res.backend ?? "";
        this.vaultSessionOnly = Boolean(res.session_only);
      }
    } catch {
      // Keep cached list
    }
    this.render();
  }

  private updateComposerSecretDetection(): void {
    const found = detectSecretInText(this.composerText);
    if (found && found.value === this.dismissedSecretValue) {
      this.detectedSecret = null;
      return;
    }
    this.detectedSecret = found;
  }

  private async handleMoveDetectedSecretToVault(): Promise<void> {
    const det = this.detectedSecret;
    if (!det) return;
    const res = await this.api.setSecret(det.suggestedName, det.value, true);
    if (!res.ok) {
      this.showToast(res.error ?? "Failed to store secret in Keys", true);
      return;
    }
    this.secrets = res.secrets ?? this.secrets;
    this.vaultBackend = res.backend ?? this.vaultBackend;
    this.composerText = this.composerText.split(det.value).join(`$${det.suggestedName}`);
    this.detectedSecret = null;
    this.dismissedSecretValue = "";
    this.updateComposerSecretDetection();
    this.showToast(`Moved to Keys as $${det.suggestedName} (enabled for session).`);
    this.render();
    this.root.querySelector<HTMLTextAreaElement>("#composer-input")?.focus();
  }

  private async handleSaveSecretFromModal(): Promise<void> {
    const nameEl = this.root.querySelector<HTMLInputElement>("#key-draft-name");
    const valEl = this.root.querySelector<HTMLInputElement>("#key-draft-value");
    const enEl = this.root.querySelector<HTMLInputElement>("#key-draft-enabled");
    this.keyDraftName = nameEl?.value.trim() ?? this.keyDraftName;
    this.keyDraftValue = valEl?.value.trim() ?? this.keyDraftValue;
    this.keyDraftEnabled = enEl ? enEl.checked : this.keyDraftEnabled;
    if (!this.keyDraftName || !this.keyDraftValue) {
      this.showToast("Key name and secret value are required.", true);
      return;
    }
    this.keySaving = true;
    this.render();
    try {
      const res = await this.api.setSecret(this.keyDraftName, this.keyDraftValue, this.keyDraftEnabled);
      if (!res.ok) {
        this.showToast(res.error ?? "Failed to save secret", true);
      } else {
        this.secrets = res.secrets ?? [];
        this.vaultBackend = res.backend ?? this.vaultBackend;
        this.keyDraftName = "";
        this.keyDraftValue = "";
        this.keyDraftEnabled = true;
        this.showToast("Secret saved to local vault.");
      }
    } finally {
      this.keySaving = false;
      this.render();
    }
  }

  private getPaletteCommands(): PaletteCommand[] {
    return [
      { id: "new_session", title: "New Session", run: () => this.createNewSession() },
      {
        id: "mode_intent",
        title: "Switch to Intent View (Chat & Proposal)",
        run: () => {
          this.stageMode = "intent";
          this.render();
        },
      },
      {
        id: "mode_exec",
        title: "Switch to Execution View (Plan & Run)",
        run: () => {
          this.stageMode = "execution";
          this.render();
        },
      },
      {
        id: "layout_single",
        title: "Layout: Single-Pane Focus",
        run: () => {
          this.layoutMode = "single";
          this.render();
        },
      },
      {
        id: "layout_split",
        title: "Layout: Split View (Intent + Execution)",
        run: () => {
          this.layoutMode = "split";
          this.render();
        },
      },
      {
        id: "layout_drawer",
        title: "Layout: Execution Slide-Over Drawer",
        run: () => {
          this.layoutMode = "drawer";
          this.render();
        },
      },
      { id: "insp_files", title: "Inspector: Files & Git Diff", shortcut: "Ctrl+I", run: () => this.openInspector("files") },
      { id: "insp_docs", title: "Inspector: proposal.md / plan.md / Delivery Report", run: () => this.openInspector("docs") },
      { id: "templates", title: "Open Intent & Guarantee Templates", run: () => this.openTemplates(false) },
      { id: "insp_traj", title: "Inspector: Trajectory & Telemetry", run: () => this.openInspector("trajectory") },
      { id: "push_prop", title: "Send proposal.md to Execution", run: () => this.handlePushProposal() },
      { id: "approve_plan", title: "Approve Verified Plan & Run L1", run: () => this.handleApprovePlan() },
      { id: "rollback", title: "Rollback Workspace to Git Baseline", run: () => this.handleRollback() },
      { id: "keys", title: "Open Keys & Secret Vault", run: () => this.openKeys() },
      { id: "settings", title: "Open Settings (Models, Permissions, Workspace)", run: () => this.openSettings("models") },
      {
        id: "toggle_sidebar",
        title: "Toggle Left Sidebar",
        shortcut: "Ctrl+B",
        run: () => {
          this.sidebarCollapsed = !this.sidebarCollapsed;
          this.render();
        },
      },
    ];
  }

  private bindGlobalShortcuts(): void {
    window.addEventListener("keydown", (e) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "k") {
        e.preventDefault();
        this.paletteOpen = !this.paletteOpen;
        this.paletteQuery = "";
        this.paletteIndex = 0;
        this.render();
        if (this.paletteOpen) {
          this.root.querySelector<HTMLInputElement>("#palette-input")?.focus();
        }
      } else if (mod && e.key.toLowerCase() === "b") {
        e.preventDefault();
        this.sidebarCollapsed = !this.sidebarCollapsed;
        this.render();
      } else if (mod && e.key.toLowerCase() === "i") {
        e.preventDefault();
        this.insp.open = !this.insp.open;
        if (this.insp.open && this.insp.tab === "files") {
          void this.refreshWorkspaceTree("").then(() => this.refreshWorkspaceGit()).then(() => this.render());
        }
        this.render();
      } else if (e.key === "Escape") {
        if (this.paletteOpen) {
          this.paletteOpen = false;
          this.render();
        } else if (this.templatesOpen) {
          this.templatesOpen = false;
          this.render();
        } else if (this.keysOpen) {
          this.keysOpen = false;
          this.render();
        } else if (this.settingsOpen) {
          this.settingsOpen = false;
          this.render();
        }
      }
    });
  }

  private computePopover(text: string): void {
    this.popoverIndex = 0;
    const trimmed = text.trimStart();
    if (trimmed.startsWith("/") && !trimmed.includes(" ")) {
      const q = trimmed.toLowerCase();
      this.popoverItems = SLASH_COMMANDS.filter((c) => c.label.startsWith(q));
      return;
    }
    const atMatch = text.match(/(?:^|\s)@([A-Za-z0-9_./-]*)$/);
    if (atMatch) {
      const q = (atMatch[1] ?? "").toLowerCase();
      this.popoverItems = this.flatWorkspaceFiles
        .filter((f) => f.toLowerCase().includes(q))
        .slice(0, 12)
        .map((f) => ({ label: `@${f}`, desc: "Workspace file", insert: `@${f} ` }));
      return;
    }
    this.popoverItems = [];
  }

  private applyPopoverSelection(idx: number): void {
    const item = this.popoverItems[idx];
    if (!item) return;
    if (item.isCommand) {
      this.composerText = "";
      this.popoverItems = [];
      void this.executeSlashCommand(item.insert);
      return;
    }
    this.composerText = this.composerText.replace(/@[A-Za-z0-9_./-]*$/, item.insert);
    this.popoverItems = [];
    this.render();
    const ta = this.root.querySelector<HTMLTextAreaElement>("#composer-input");
    if (ta) {
      ta.focus();
      ta.selectionStart = ta.selectionEnd = ta.value.length;
    }
  }

  private async executeSlashCommand(cmd: string): Promise<void> {
    switch (cmd) {
      case "/proposal":
        await this.sendChat("", true);
        break;
      case "/templates":
        await this.openTemplates(false);
        break;
      case "/push":
        await this.handlePushProposal();
        break;
      case "/approve":
        await this.handleApprovePlan();
        break;
      case "/rollback":
        await this.handleRollback();
        break;
      case "/new":
        await this.createNewSession();
        break;
      case "/files":
        this.openInspector("files");
        break;
      case "/docs":
        this.openInspector("docs");
        break;
      case "/trajectory":
        this.openInspector("trajectory");
        break;
      case "/keys":
        await this.openKeys();
        break;
      case "/settings":
        this.openSettings("models");
        break;
      default:
        this.showToast(`Unknown command: ${cmd}`, true);
    }
  }

  private async sendChat(rawMessage: string, generateProposal = false): Promise<void> {
    const msg = rawMessage.trim();
    if (!msg && !generateProposal) return;

    if (msg.startsWith("/") && !generateProposal) {
      const cmd = msg.split(/\s+/)[0] ?? "";
      if (SLASH_COMMANDS.some((c) => c.label === cmd)) {
        this.composerText = "";
        this.popoverItems = [];
        await this.executeSlashCommand(cmd);
        return;
      }
    }

    const previousComposer = this.composerText;
    this.popoverItems = [];
    if (this.layoutMode === "single") this.stageMode = "intent";
    this.streaming.intentText = "";
    this.streaming.intentReasoning = "";

    const res = await this.api.intentChat(msg, {
      generate_proposal: generateProposal,
      stream: true,
      tier: this.activeTier,
    });
    if (!res.ok) {
      // Preserve user's drafted message so failed sends (e.g. model not loaded) never lose input.
      this.composerText = previousComposer || rawMessage;
      this.showToast(res.error ?? "Chat request failed", true);
      if (res.state) this.state = res.state;
      this.render();
      return;
    }
    this.composerText = "";
    if (res.state) {
      this.state = res.state;
    }
    if (!res.streaming) {
      await this.syncStateAndSessions();
    } else {
      this.render({ autoScrollFeed: true });
    }
  }

  private async handlePushProposal(): Promise<void> {
    const proposal = this.state?.proposal_md?.trim() ?? "";
    if (!proposal) {
      this.showToast("Draft a proposal.md first in Intent chat or Docs drawer.", true);
      return;
    }
    if (this.layoutMode === "single") this.stageMode = "execution";
    const res = await this.api.pushProposal(proposal, {
      conflictDemo: false,
      mockMode: isTrialMode ? Boolean(this.config?.mock_mode) : false,
      async: true,
    });
    if (!res.ok) {
      this.showToast(res.error ?? "Failed to push proposal", true);
    }
    if (res.state) this.state = res.state;
    this.render({ autoScrollFeed: true });
  }

  private async handleApprovePlan(): Promise<void> {
    const res = await this.api.approvePlan(true);
    if (!res.ok) {
      this.showToast(res.error ?? "Unable to approve plan", true);
    }
    if (res.state) this.state = res.state;
    this.render({ autoScrollFeed: true });
  }

  private async handleRejectPlan(): Promise<void> {
    const reason = window.prompt("What should change in plan.md?", "Refine allowlist and steps");
    if (reason === null) return;
    const res = await this.api.rejectPlan(reason);
    if (!res.ok) this.showToast(res.error ?? "Unable to reject plan", true);
    if (res.state) this.state = res.state;
    this.render();
  }

  private async handleEscalateL2(): Promise<void> {
    const res = await this.api.escalateToL2(true);
    if (!res.ok) this.showToast(res.error ?? "Escalation failed", true);
    if (res.state) this.state = res.state;
    this.render({ autoScrollFeed: true });
  }

  private async handleRollback(): Promise<void> {
    const res = await this.api.rollback();
    if (!res.ok) {
      this.showToast(res.error ?? "Rollback failed", true);
      return;
    }
    if (res.state) this.state = res.state;
    this.showToast("Workspace rolled back to clean Git snapshot.");
    await this.refreshWorkspaceGit();
    this.render();
  }

  private async createNewSession(): Promise<void> {
    const res = await this.api.createSession();
    if (!res.ok) {
      this.showToast(res.error ?? "Unable to create session", true);
      return;
    }
    if (res.state) this.state = res.state;
    this.events = [];
    this.streaming = { intentText: "", intentReasoning: "", execText: "", execReasoning: "" };
    if (this.layoutMode === "single") this.stageMode = "intent";
    await this.syncStateAndSessions();
  }

  private async loadSession(id: string): Promise<void> {
    const res = await this.api.loadSession(id);
    if (!res.ok) {
      this.showToast(res.error ?? "Unable to load session", true);
      return;
    }
    if (res.state) this.state = res.state;
    this.events = res.events ?? [];
    this.streaming = { intentText: "", intentReasoning: "", execText: "", execReasoning: "" };
    this.render();
  }

  private async switchWorkspace(path: string): Promise<void> {
    const res = await this.api.setWorkspace(path);
    if (!res.ok) {
      this.showToast(res.error ?? "Unable to switch workspace", true);
      return;
    }
    const cfg = await this.api.getConfig();
    if (cfg.ok && cfg.config) this.config = cfg.config;
    if (this.state && res.workspace) this.state.workspace = res.workspace;
    this.insp.treeByPath = {};
    this.insp.expandedDirs.clear();
    this.insp.selectedFile = null;
    await this.refreshWorkspaceTree("");
    await this.syncStateAndSessions();
    this.showToast(`Workspace: ${res.workspace?.path ?? path}`);
  }

  private async browseWorkspace(): Promise<void> {
    const res = await this.api.browseWorkspace(this.state?.workspace?.path);
    if (res.cancelled) return;
    if (!res.ok) {
      this.showToast(res.error ?? "Folder picker unavailable", true);
      this.openSettings("workspace");
      return;
    }
    const cfg = await this.api.getConfig();
    if (cfg.ok && cfg.config) this.config = cfg.config;
    if (this.state && res.workspace) this.state.workspace = res.workspace;
    this.insp.treeByPath = {};
    this.insp.expandedDirs.clear();
    this.insp.selectedFile = null;
    await this.refreshWorkspaceTree("");
    await this.syncStateAndSessions();
    this.showToast(`Opened ${res.workspace?.path ?? "workspace"}`);
  }

  private syncSettingsInputsIntoDraft(): void {
    const draft = this.settingsDraft;
    if (!draft) return;

    if (this.settingsTab === "models") {
      const prov = draft.providers.find((p) => p.id === draft.selectedProviderId);
      if (prov) {
        const nameEl = this.root.querySelector<HTMLInputElement>("#prov-name");
        const urlEl = this.root.querySelector<HTMLInputElement>("#prov-url");
        const keyEl = this.root.querySelector<HTMLInputElement>("#prov-key");
        const modelsEl = this.root.querySelector<HTMLInputElement>("#prov-models");
        const thinkEl = this.root.querySelector<HTMLSelectElement>("#prov-thinking");
        const maxTokEl = this.root.querySelector<HTMLSelectElement>("#prov-maxtokens");
        const devEl = this.root.querySelector<HTMLSelectElement>("#prov-devrole");
        if (nameEl) prov.name = nameEl.value.trim();
        if (urlEl) prov.base_url = urlEl.value.trim();
        if (keyEl && keyEl.value.trim()) prov.draft_api_key = keyEl.value.trim();
        if (modelsEl) {
          prov.models = modelsEl.value
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
        }
        if (thinkEl) prov.compat.thinking_format = thinkEl.value;
        if (maxTokEl) prov.compat.max_tokens_field = maxTokEl.value;
        if (devEl) prov.compat.supports_developer_role = devEl.value === "true";
      }
      const rip = this.root.querySelector<HTMLSelectElement>("#role-intent-prov");
      const rim = this.root.querySelector<HTMLInputElement>("#role-intent-model");
      const rl1p = this.root.querySelector<HTMLSelectElement>("#role-l1-prov");
      const rl1m = this.root.querySelector<HTMLInputElement>("#role-l1-model");
      const rl2p = this.root.querySelector<HTMLSelectElement>("#role-l2-prov");
      const rl2m = this.root.querySelector<HTMLInputElement>("#role-l2-model");
      if (rip) draft.intentProviderId = rip.value;
      if (rim) draft.intentModel = rim.value.trim();
      if (rl1p) draft.l1ProviderId = rl1p.value;
      if (rl1m) draft.l1Model = rl1m.value.trim();
      if (rl2p) draft.l2ProviderId = rl2p.value;
      if (rl2m) draft.l2Model = rl2m.value.trim();
    } else if (this.settingsTab === "permissions") {
      const em = this.root.querySelector<HTMLSelectElement>("#perm-exec-mode");
      const sm = this.root.querySelector<HTMLInputElement>("#perm-strict-mode");
      const an = this.root.querySelector<HTMLInputElement>("#perm-allow-network");
      const mi = this.root.querySelector<HTMLInputElement>("#perm-max-iter");
      const mr = this.root.querySelector<HTMLInputElement>("#perm-max-rej");
      const ar = this.root.querySelector<HTMLInputElement>("#perm-auto-rollback");
      if (em) {
        draft.permissions.execution_mode = em.value as ExecutionMode;
      }
      if (sm) draft.permissions.strict_mode = sm.checked;
      if (an) draft.permissions.allow_network = an.checked;
      if (mi) draft.permissions.max_iterations = Math.max(2, Number(mi.value) || 24);
      if (mr) draft.permissions.max_plan_rejections = Math.max(1, Number(mr.value) || 3);
      if (ar) draft.permissions.auto_rollback = ar.checked;
    } else if (this.settingsTab === "workspace") {
      const wsEl = this.root.querySelector<HTMLInputElement>("#ws-path-input");
      if (wsEl) draft.workspacePath = wsEl.value.trim();
      const leEl = this.root.querySelector<HTMLInputElement>("#local-engine-url");
      if (leEl) this.localEngineUrlDraft = leEl.value.trim();
    } else if (this.settingsTab === "general") {
      const pt = this.root.querySelector<HTMLSelectElement>("#gen-planner-tier");
      const mm = this.root.querySelector<HTMLInputElement>("#gen-mock-mode");
      if (pt) draft.plannerTier = pt.value === "L1" ? "L1" : "L2";
      if (mm) draft.mockMode = mm.checked;
    }
  }

  private buildConfigPayloadFromDraft(draft: SettingsDraft): Record<string, unknown> {
    const providersPayload = draft.providers.map((p) => ({
      id: p.id,
      name: p.name,
      preset: p.preset,
      base_url: p.base_url,
      api_key_env: p.api_key_env,
      ...(p.draft_api_key ? { api_key: p.draft_api_key } : {}),
      ...(p.clear_api_key ? { clear_api_key: true } : {}),
      models: p.models,
      timeout_ms: p.timeout_ms,
      compat: p.compat,
    }));

    const payload: Record<string, unknown> = {
      providers: providersPayload,
      intent_provider_id: draft.intentProviderId,
      intent_model: draft.intentModel,
      l1_provider_id: draft.l1ProviderId,
      l1_model: draft.l1Model,
      l2_provider_id: draft.l2ProviderId,
      l2_model: draft.l2Model,
      planner_tier: draft.plannerTier,
      permissions: draft.permissions,
    };

    if (isTrialMode) {
      payload.mock_mode = draft.mockMode;
    }
    return payload;
  }

  private async saveSettings(): Promise<void> {
    if (!this.settingsDraft) return;
    this.syncSettingsInputsIntoDraft();
    this.settingsSaving = true;
    this.render();
    try {
      const payload = this.buildConfigPayloadFromDraft(this.settingsDraft);
      const res = await this.api.saveConfig(payload);
      if (!res.ok) {
        this.showToast(res.error ?? "Failed to save settings", true);
      } else {
        if (res.config) this.config = res.config;
        const sbRes = await this.api.getSandboxInfo().catch(() => null);
        if (sbRes && sbRes.ok) this.sandboxInfo = sbRes;
        this.activeTier = this.settingsDraft.plannerTier;
        this.settingsOpen = false;
        this.showToast("Settings saved.");
      }
    } finally {
      this.settingsSaving = false;
      this.render();
    }
  }

  private async testSettingsConnection(): Promise<void> {
    if (!this.settingsDraft) return;
    this.syncSettingsInputsIntoDraft();
    const prov = this.settingsDraft.providers.find((p) => p.id === this.settingsDraft?.selectedProviderId);
    this.settingsTesting = true;
    this.testResult = null;
    this.render();
    try {
      const payload = this.buildConfigPayloadFromDraft(this.settingsDraft);
      this.testResult = await this.api.testConnection({
        ...payload,
        provider_id: prov?.id ?? "",
        model: prov?.models[0] ?? this.settingsDraft.l2Model,
      });
    } catch (err) {
      this.testResult = {
        ok: false,
        http_status: 0,
        latency_ms: 0,
        model: prov?.models[0] ?? "",
        base_url: prov?.base_url ?? "",
        error: String(err),
      };
    } finally {
      this.settingsTesting = false;
      this.render();
    }
  }

  private render(opts: { preserveScroll?: boolean; autoScrollFeed?: boolean } = {}): void {
    // Capture focus & scroll positions before DOM swap
    const activeId = document.activeElement?.id ?? "";
    const prevScroll = new Map<string, number>();
    if (opts.preserveScroll !== false) {
      for (const id of ["main-feed-scroll", "intent-feed-scroll", "exec-feed-scroll"]) {
        const el = this.root.querySelector<HTMLElement>(`#${id}`);
        if (el) prevScroll.set(id, el.scrollTop);
      }
    }

    const authorizedSecretCount = this.secrets.filter((s) => s.enabled).length;

    const sidebarHtml = renderSidebar({
      collapsed: this.sidebarCollapsed,
      workspace: this.state?.workspace ?? null,
      config: this.config,
      sessions: this.sessions,
      activeSessionId: this.state?.run_id ?? "",
      authorizedSecretCount,
      totalSecretCount: this.secrets.length,
    });

    const stageHtml = renderMainStage({
      sidebarCollapsed: this.sidebarCollapsed,
      inspectorOpen: this.insp.open,
      stageMode: this.stageMode,
      layoutMode: this.layoutMode,
      activeTier: this.activeTier,
      state: this.state,
      config: this.config,
      events: this.events,
      streaming: this.streaming,
      composerText: this.composerText,
      popoverItems: this.popoverItems,
      popoverIndex: this.popoverIndex,
      connected: this.connected,
      isTrial: isTrialMode,
      webGpuStatus:
        this.config?.intent_provider_id === "thermal-q4-webgpu" ||
        this.thermalQ4Status?.state === "ready" ||
        this.thermalQ4Status?.state === "loading"
          ? this.thermalQ4Status
          : this.webGpuStatus,
      localEngineStatus: this.localEngineStatus,
      sandboxInfo: this.sandboxInfo,
      detectedSecret: this.detectedSecret,
      authorizedSecretCount,
    });

    const phpRuntimeEnabled = this.isPhpRuntimeEnabled();
    const inspectorHtml = renderInspectorDrawer({
      insp: this.insp,
      state: this.state,
      events: this.events,
      isTrial: isTrialMode,
      phpRuntimeEnabled,
      phpPreviewStatus: phpRuntimeEnabled ? this.phpPreviewStatus : null,
    });

    const settingsHtml =
      this.settingsOpen && this.settingsDraft
        ? renderSettingsModal({
            open: true,
            tab: this.settingsTab,
            draft: this.settingsDraft,
            config: this.config,
            workspace: this.state?.workspace ?? null,
            testResult: this.testResult,
            testing: this.settingsTesting,
            saving: this.settingsSaving,
            isTrial: isTrialMode,
            webGpuStatus: this.webGpuStatus,
            thermalQ4Status: this.thermalQ4Status,
            localEngineStatus: this.localEngineStatus,
            localEngineUrlDraft: this.localEngineUrlDraft,
            localEngineConnecting: this.localEngineConnecting,
            sandboxInfo: this.sandboxInfo,
          })
        : "";

    const keysHtml = this.keysOpen
      ? renderKeysModal({
          open: true,
          secrets: this.secrets,
          backend: this.vaultBackend,
          draftName: this.keyDraftName,
          draftValue: this.keyDraftValue,
          draftEnabled: this.keyDraftEnabled,
          saving: this.keySaving,
          isTrial: isTrialMode,
          localEngineConnected: Boolean(this.localEngineStatus?.connected),
          sessionOnly: this.vaultSessionOnly,
        })
      : "";

    const templatesHtml = this.templatesOpen
      ? renderTemplatesModal({
          open: true,
          templates: this.templates,
          templatesDir: this.templatesDir,
          draft: this.tmplDraft,
        })
      : "";

    const paletteHtml = renderCommandPalette({
      open: this.paletteOpen,
      query: this.paletteQuery,
      commands: this.getPaletteCommands(),
      selectedIndex: this.paletteIndex,
    });

    this.root.innerHTML = `
      <div class="app-shell">
        ${sidebarHtml}
        ${stageHtml}
        ${inspectorHtml}
      </div>
      ${settingsHtml}
      ${keysHtml}
      ${templatesHtml}
      ${paletteHtml}
      <div id="app-toast" class="toast ${this.toastText ? "" : "hidden"} ${this.toastIsErr ? "err" : ""}">${this.toastText}</div>
    `;

    this.bindDomEvents();
    if (isTrialMode) {
      this.syncPhpPreviewOverlay();
    }

    // Restore scroll or auto-scroll feeds to bottom
    for (const id of ["main-feed-scroll", "intent-feed-scroll", "exec-feed-scroll"]) {
      const el = this.root.querySelector<HTMLElement>(`#${id}`);
      if (!el) continue;
      if (opts.autoScrollFeed) {
        el.scrollTop = el.scrollHeight;
      } else if (prevScroll.has(id)) {
        el.scrollTop = prevScroll.get(id) ?? 0;
      }
    }

    // Auto-size composer textarea & restore focus if typing
    const ta = this.root.querySelector<HTMLTextAreaElement>("#composer-input");
    if (ta) {
      ta.style.height = "auto";
      ta.style.height = `${Math.min(180, Math.max(24, ta.scrollHeight))}px`;
      if (activeId === "composer-input") {
        ta.focus();
        ta.selectionStart = ta.selectionEnd = ta.value.length;
      }
    }
    if (activeId === "palette-input") {
      const pi = this.root.querySelector<HTMLInputElement>("#palette-input");
      if (pi) {
        pi.focus();
        pi.selectionStart = pi.selectionEnd = pi.value.length;
      }
    }
  }

  private bindDomEvents(): void {
    // Sidebar controls
    this.root.querySelector("#btn-collapse-sidebar")?.addEventListener("click", () => {
      this.sidebarCollapsed = true;
      this.render();
    });
    this.root.querySelector("#btn-expand-sidebar")?.addEventListener("click", () => {
      this.sidebarCollapsed = false;
      this.render();
    });
    this.root.querySelector("#btn-new-session")?.addEventListener("click", () => {
      void this.createNewSession();
    });
    this.root.querySelector("#btn-open-settings")?.addEventListener("click", () => {
      this.openSettings("models");
    });
    this.root.querySelector("#btn-open-templates")?.addEventListener("click", () => {
      void this.openTemplates(false);
    });
    this.root.querySelector("#btn-topbar-templates")?.addEventListener("click", () => {
      void this.openTemplates(false);
    });
    this.root.querySelector("#btn-open-keys")?.addEventListener("click", () => {
      void this.openKeys();
    });
    this.root.querySelector("#btn-topbar-keys")?.addEventListener("click", () => {
      void this.openKeys();
    });
    this.root.querySelector("#btn-topbar-sandbox")?.addEventListener("click", () => {
      this.openSettings("permissions");
    });
    this.root.querySelector("#btn-hero-configure")?.addEventListener("click", () => {
      this.openSettings("models");
    });
    this.root.querySelector("#btn-hero-load-webgpu")?.addEventListener("click", () => {
      void this.triggerLoadWebGpu();
    });
    this.root.querySelector("#btn-topbar-engine")?.addEventListener("click", () => {
      this.openSettings(this.localEngineStatus?.connected ? "workspace" : "models");
    });
    this.root.querySelector("#btn-open-palette")?.addEventListener("click", () => {
      this.paletteOpen = true;
      this.paletteQuery = "";
      this.paletteIndex = 0;
      this.render();
      this.root.querySelector<HTMLInputElement>("#palette-input")?.focus();
    });
    this.root.querySelector("#btn-sidebar-browse")?.addEventListener("click", () => {
      void this.browseWorkspace();
    });
    this.root.querySelector<HTMLSelectElement>("#sidebar-ws-select")?.addEventListener("change", (e) => {
      const val = (e.currentTarget as HTMLSelectElement).value;
      if (val) void this.switchWorkspace(val);
    });

    // Session items (load / rename / delete)
    this.root.querySelectorAll<HTMLElement>("[data-load-session]").forEach((el) => {
      el.addEventListener("click", (e) => {
        const target = e.target as HTMLElement;
        if (target.closest("[data-rename-session]") || target.closest("[data-delete-session]")) return;
        const id = el.dataset.loadSession;
        if (id) void this.loadSession(id);
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-rename-session]").forEach((el) => {
      el.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = el.dataset.renameSession;
        if (!id) return;
        const nextTitle = window.prompt("Rename session:");
        if (!nextTitle?.trim()) return;
        const res = await this.api.renameSession(id, nextTitle.trim());
        if (!res.ok) this.showToast(res.error ?? "Rename failed", true);
        await this.syncStateAndSessions();
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-delete-session]").forEach((el) => {
      el.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = el.dataset.deleteSession;
        if (!id) return;
        const res = await this.api.deleteSession(id);
        if (!res.ok) this.showToast(res.error ?? "Delete failed", true);
        await this.syncStateAndSessions();
      });
    });

    // Topbar Mode & Layout switchers
    this.root.querySelectorAll<HTMLElement>("[data-stage-mode]").forEach((el) => {
      el.addEventListener("click", () => {
        this.stageMode = el.dataset.stageMode === "execution" ? "execution" : "intent";
        if (this.layoutMode === "drawer" && this.stageMode === "execution") {
          this.layoutMode = "single";
        }
        this.render();
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-layout-mode]").forEach((el) => {
      el.addEventListener("click", () => {
        const m = el.dataset.layoutMode;
        if (m === "single" || m === "split" || m === "drawer") {
          this.layoutMode = m;
          this.render();
        }
      });
    });
    this.root.querySelector("#btn-toggle-inspector")?.addEventListener("click", () => {
      this.insp.open = !this.insp.open;
      if (this.insp.open && this.insp.tab === "files") {
        void this.refreshWorkspaceTree("").then(() => this.refreshWorkspaceGit()).then(() => this.render());
      }
      this.render();
    });

    // Stage workflow actions & starter chips
    this.root.querySelectorAll<HTMLElement>("[data-starter]").forEach((el) => {
      el.addEventListener("click", () => {
        const text = el.dataset.starter ?? "";
        if (text) void this.sendChat(text, false);
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-open-doc]").forEach((el) => {
      el.addEventListener("click", () => {
        const raw = el.dataset.openDoc;
        const doc = raw === "plan" ? "plan" : raw === "report" ? "report" : "proposal";
        this.openInspector("docs", { doc });
      });
    });
    this.root.querySelector("#btn-save-proposal-as-template")?.addEventListener("click", () => {
      void this.openTemplates(true);
    });
    this.root.querySelector("#btn-doc-save-template")?.addEventListener("click", () => {
      void this.openTemplates(true);
    });
    this.root.querySelector("#btn-push-proposal")?.addEventListener("click", () => void this.handlePushProposal());
    this.root.querySelector("#btn-push-proposal-exec")?.addEventListener("click", () => void this.handlePushProposal());
    this.root.querySelector("#btn-go-intent")?.addEventListener("click", () => {
      this.stageMode = "intent";
      this.render();
    });
    this.root.querySelector("#btn-approve-plan")?.addEventListener("click", () => void this.handleApprovePlan());
    this.root.querySelector("#btn-reject-plan")?.addEventListener("click", () => void this.handleRejectPlan());
    this.root.querySelector("#btn-escalate-l2")?.addEventListener("click", () => void this.handleEscalateL2());
    this.root.querySelector("#btn-rollback")?.addEventListener("click", () => void this.handleRollback());
    this.root.querySelector("#btn-rollback-done")?.addEventListener("click", () => void this.handleRollback());
    this.root.querySelector("#btn-open-diff-drawer")?.addEventListener("click", () => {
      this.openInspector("files", { gitDiff: true });
    });

    // Markdown copy buttons
    this.root.querySelectorAll<HTMLElement>("[data-copy-code]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const code = btn.dataset.copyCode ?? "";
        try {
          await navigator.clipboard.writeText(code);
          btn.textContent = "Copied";
          window.setTimeout(() => (btn.textContent = "Copy"), 1400);
        } catch {
          this.showToast("Clipboard unavailable", true);
        }
      });
    });

    // Composer events
    const composer = this.root.querySelector<HTMLTextAreaElement>("#composer-input");
    if (composer) {
      composer.addEventListener("input", () => {
        this.composerText = composer.value;
        composer.style.height = "auto";
        composer.style.height = `${Math.min(180, Math.max(24, composer.scrollHeight))}px`;
        const hadPop = this.popoverItems.length > 0;
        const prevSecret = this.detectedSecret?.value ?? "";
        this.computePopover(this.composerText);
        this.updateComposerSecretDetection();
        const nextSecret = this.detectedSecret?.value ?? "";
        if (hadPop || this.popoverItems.length > 0 || prevSecret !== nextSecret) {
          this.render();
        }
      });
      composer.addEventListener("keydown", (e) => {
        if (this.popoverItems.length > 0) {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            this.popoverIndex = (this.popoverIndex + 1) % this.popoverItems.length;
            this.render();
            return;
          }
          if (e.key === "ArrowUp") {
            e.preventDefault();
            this.popoverIndex = (this.popoverIndex - 1 + this.popoverItems.length) % this.popoverItems.length;
            this.render();
            return;
          }
          if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
            e.preventDefault();
            this.applyPopoverSelection(this.popoverIndex);
            return;
          }
          if (e.key === "Escape") {
            this.popoverItems = [];
            this.render();
            return;
          }
        }
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          if (!this.state?.busy) {
            void this.sendChat(this.composerText, false);
          }
        }
      });
    }
    this.root.querySelectorAll<HTMLElement>("[data-pop-idx]").forEach((el) => {
      el.addEventListener("click", () => {
        this.applyPopoverSelection(Number(el.dataset.popIdx ?? "0"));
      });
    });
    this.root.querySelector<HTMLSelectElement>("#composer-tier-select")?.addEventListener("change", (e) => {
      this.activeTier = (e.currentTarget as HTMLSelectElement).value === "L1" ? "L1" : "L2";
      this.render();
    });
    this.root.querySelector("#btn-send-msg")?.addEventListener("click", () => {
      void this.sendChat(this.composerText, false);
    });
    this.root.querySelector("#btn-draft-proposal")?.addEventListener("click", () => {
      void this.sendChat(this.composerText, true);
    });
    this.root.querySelector("#btn-stop-run")?.addEventListener("click", async () => {
      await this.api.stopRun();
      this.showToast("Stop requested.");
    });

    // Inspector Drawer controls
    this.root.querySelector("#btn-close-inspector")?.addEventListener("click", () => {
      this.insp.open = false;
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-insp-tab]").forEach((el) => {
      el.addEventListener("click", () => {
        const t = el.dataset.inspTab;
        if (
          t === "files" ||
          t === "docs" ||
          t === "trajectory" ||
          (isTrialMode && this.isPhpRuntimeEnabled() && t === "preview")
        ) {
          this.openInspector(t);
          if (isTrialMode && t === "preview" && this.api.syncAndGotoPhpPreview) {
            void this.api.syncAndGotoPhpPreview(this.phpPreviewStatus?.url || "/index.php").catch(() => {});
          }
        }
      });
    });
    if (isTrialMode) {
      this.root.querySelector("#form-php-preview-url")?.addEventListener("submit", (e) => {
        e.preventDefault();
        const input = this.root.querySelector<HTMLInputElement>("#input-php-preview-url");
        const url = input?.value?.trim() || "/index.php";
        if (this.api.syncAndGotoPhpPreview) {
          void this.api.syncAndGotoPhpPreview(url).catch((err) => {
            this.showToast(`PHP preview error: ${String(err)}`, true);
          });
        }
      });
      this.root.querySelector("#btn-php-preview-lint")?.addEventListener("click", async () => {
        if (!this.api.lintPhpPreview) return;
        try {
          const res = await this.api.lintPhpPreview();
          this.showToast(res.ok ? "PHP lint passed (0 syntax errors)." : "PHP lint reported syntax errors.", !res.ok);
        } catch (err) {
          this.showToast(`PHP lint failed: ${String(err)}`, true);
        }
      });
      this.root.querySelector("#btn-php-preview-reset-db")?.addEventListener("click", async () => {
        if (!this.api.resetPhpPreviewDb) return;
        try {
          await this.api.resetPhpPreviewDb();
          this.showToast("Isolated preview SQLite DB reset.");
          if (this.api.syncAndGotoPhpPreview) {
            await this.api.syncAndGotoPhpPreview(this.phpPreviewStatus?.url || "/index.php");
          }
        } catch (err) {
          this.showToast(`DB reset failed: ${String(err)}`, true);
        }
      });
    }
    this.root.querySelector("#btn-files-mode")?.addEventListener("click", () => {
      this.insp.showGitDiff = false;
      this.render();
    });
    this.root.querySelector("#btn-gitdiff-mode")?.addEventListener("click", async () => {
      this.insp.showGitDiff = true;
      await this.refreshWorkspaceGit();
      this.render();
    });
    this.root.querySelector("#btn-refresh-tree")?.addEventListener("click", async () => {
      await this.refreshWorkspaceTree("");
      await this.refreshWorkspaceGit();
      this.render();
    });
    this.root.querySelector("#btn-export-zip")?.addEventListener("click", async () => {
      if (!this.api.exportWorkspaceZip) return;
      const { filename, blob } = await this.api.exportWorkspaceZip();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    });
    this.root.querySelectorAll<HTMLElement>("[data-toggle-dir]").forEach((el) => {
      el.addEventListener("click", async () => {
        const p = el.dataset.toggleDir ?? "";
        if (this.insp.expandedDirs.has(p)) {
          this.insp.expandedDirs.delete(p);
        } else {
          this.insp.expandedDirs.add(p);
          if (!this.insp.treeByPath[p]) {
            await this.refreshWorkspaceTree(p);
          }
        }
        this.render();
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-open-file]").forEach((el) => {
      el.addEventListener("click", () => {
        const p = el.dataset.openFile;
        if (p) void this.openWorkspaceFile(p);
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-mention-file]").forEach((el) => {
      el.addEventListener("click", () => {
        const p = el.dataset.mentionFile;
        if (!p) return;
        this.composerText = `${this.composerText}${this.composerText && !this.composerText.endsWith(" ") ? " " : ""}@${p} `;
        this.render();
        this.root.querySelector<HTMLTextAreaElement>("#composer-input")?.focus();
      });
    });

    // Docs tab controls
    this.root.querySelectorAll<HTMLElement>("[data-doc-tab]").forEach((el) => {
      el.addEventListener("click", () => {
        const raw = el.dataset.docTab;
        this.insp.activeDoc = raw === "plan" ? "plan" : raw === "report" ? "report" : "proposal";
        this.insp.editingDoc = false;
        this.render();
      });
    });
    this.root.querySelector("#btn-edit-doc")?.addEventListener("click", () => {
      if (this.insp.activeDoc === "report") return;
      this.insp.docDraft =
        this.insp.activeDoc === "proposal" ? (this.state?.proposal_md ?? "") : (this.state?.plan_md ?? "");
      this.insp.editingDoc = true;
      this.render();
    });
    this.root.querySelector("#btn-cancel-doc")?.addEventListener("click", () => {
      this.insp.editingDoc = false;
      this.render();
    });
    this.root.querySelector("#btn-save-doc")?.addEventListener("click", async () => {
      if (this.insp.activeDoc === "report") return;
      const ta = this.root.querySelector<HTMLTextAreaElement>("#docs-editor-ta");
      const content = ta?.value ?? this.insp.docDraft;
      const res = await this.api.saveDoc(this.insp.activeDoc, content);
      if (!res.ok) {
        this.showToast(res.error ?? "Failed to save doc", true);
        return;
      }
      if (res.state) this.state = res.state;
      this.insp.editingDoc = false;
      this.showToast(`Saved ${this.insp.activeDoc}.md`);
      this.render();
    });
    this.root.querySelector("#btn-doc-push")?.addEventListener("click", () => void this.handlePushProposal());
    this.root.querySelector("#btn-doc-verify")?.addEventListener("click", async () => {
      const res = await this.api.verifyPlan(this.state?.plan_md);
      if (res.state) this.state = res.state;
      this.showToast(res.ok ? "Plan verification complete" : (res.error ?? "Verify failed"), !res.ok);
      this.render();
    });

    // Settings Modal events
    this.root.querySelector("#settings-backdrop")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) {
        this.settingsOpen = false;
        this.render();
      }
    });
    this.root.querySelector("#btn-close-settings")?.addEventListener("click", () => {
      this.settingsOpen = false;
      this.render();
    });
    this.root.querySelector("#btn-cancel-settings")?.addEventListener("click", () => {
      this.settingsOpen = false;
      this.render();
    });
    this.root.querySelector("#btn-save-settings")?.addEventListener("click", () => void this.saveSettings());
    this.root.querySelectorAll<HTMLElement>("[data-settings-tab]").forEach((el) => {
      el.addEventListener("click", () => {
        this.syncSettingsInputsIntoDraft();
        const t = el.dataset.settingsTab;
        if (t === "models" || t === "permissions" || t === "workspace" || t === "general") {
          this.settingsTab = t;
          this.render();
        }
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-select-provider]").forEach((el) => {
      el.addEventListener("click", () => {
        this.syncSettingsInputsIntoDraft();
        if (this.settingsDraft && el.dataset.selectProvider) {
          this.settingsDraft.selectedProviderId = el.dataset.selectProvider;
          this.testResult = null;
          this.render();
        }
      });
    });
    this.root.querySelector<HTMLSelectElement>("#add-provider-preset")?.addEventListener("change", (e) => {
      const presetKey = (e.currentTarget as HTMLSelectElement).value;
      if (!presetKey || !this.settingsDraft) return;
      this.syncSettingsInputsIntoDraft();
      const preset = PROVIDER_PRESETS.find((p) => p.preset === presetKey);
      if (!preset) return;
      const newId = `${preset.id}-${Date.now().toString(36).slice(-4)}`;
      this.settingsDraft.providers.push({
        id: newId,
        name: preset.name,
        preset: preset.preset,
        base_url: preset.base_url,
        api_key_env: preset.api_key_env,
        has_api_key: false,
        api_key_source: "none",
        api_key_masked: "",
        models: [...preset.models],
        timeout_ms: 60000,
        compat: {
          supports_developer_role: preset.supports_developer_role,
          max_tokens_field: preset.max_tokens_field,
          thinking_format: preset.thinking_format,
        },
      });
      this.settingsDraft.selectedProviderId = newId;
      this.render();
    });
    this.root.querySelector("#btn-remove-provider")?.addEventListener("click", () => {
      if (!this.settingsDraft || this.settingsDraft.providers.length <= 1) return;
      this.settingsDraft.providers = this.settingsDraft.providers.filter(
        (p) => p.id !== this.settingsDraft?.selectedProviderId
      );
      this.settingsDraft.selectedProviderId = this.settingsDraft.providers[0]?.id ?? "";
      this.render();
    });
    this.root.querySelector("#btn-apply-all-roles")?.addEventListener("click", () => {
      if (!this.settingsDraft) return;
      this.syncSettingsInputsIntoDraft();
      const prov = this.settingsDraft.providers.find((p) => p.id === this.settingsDraft?.selectedProviderId);
      if (!prov) return;
      this.settingsDraft.intentProviderId = prov.id;
      this.settingsDraft.l1ProviderId = prov.id;
      this.settingsDraft.l2ProviderId = prov.id;
      if (prov.models[0]) {
        this.settingsDraft.l1Model = prov.models[0];
        this.settingsDraft.intentModel = prov.models[prov.models.length - 1] ?? prov.models[0];
        this.settingsDraft.l2Model = prov.models[prov.models.length - 1] ?? prov.models[0];
      }
      this.showToast(`Assigned ${prov.name} to Intent, L1, and L2.`);
      this.render();
    });
    this.root.querySelector("#btn-test-conn")?.addEventListener("click", () => void this.testSettingsConnection());
    this.root.querySelector("#btn-webgpu-load")?.addEventListener("click", () => {
      this.syncSettingsInputsIntoDraft();
      void this.triggerLoadWebGpu();
    });
    this.root.querySelector("#btn-webgpu-unload")?.addEventListener("click", () => {
      void this.triggerUnloadWebGpu();
    });
    this.root.querySelector("#btn-thermal-q4-load")?.addEventListener("click", () => {
      this.syncSettingsInputsIntoDraft();
      void this.triggerLoadThermalQ4();
    });
    this.root.querySelector("#btn-thermal-q4-unload")?.addEventListener("click", () => {
      void this.triggerUnloadThermalQ4();
    });
    this.root.querySelector("#btn-local-connect")?.addEventListener("click", () => {
      void this.handleConnectLocalEngine();
    });
    this.root.querySelector("#btn-local-disconnect")?.addEventListener("click", () => {
      void this.handleDisconnectLocalEngine();
    });
    // Auto-fill model when switching role provider dropdown
    for (const [selId, role] of [
      ["#role-intent-prov", "intent"],
      ["#role-l1-prov", "l1"],
      ["#role-l2-prov", "l2"],
    ] as const) {
      this.root.querySelector<HTMLSelectElement>(selId)?.addEventListener("change", () => {
        if (!this.settingsDraft) return;
        this.syncSettingsInputsIntoDraft();
        const pid =
          role === "intent"
            ? this.settingsDraft.intentProviderId
            : role === "l1"
              ? this.settingsDraft.l1ProviderId
              : this.settingsDraft.l2ProviderId;
        const prov = this.settingsDraft.providers.find((p) => p.id === pid);
        if (prov?.models[0]) {
          if (role === "intent") this.settingsDraft.intentModel = prov.models[0];
          else if (role === "l1") this.settingsDraft.l1Model = prov.models[0];
          else this.settingsDraft.l2Model = prov.models[prov.models.length - 1] ?? prov.models[0];
          this.render();
        }
      });
    }
    this.root.querySelector("#btn-paste-guard-move")?.addEventListener("click", () => {
      void this.handleMoveDetectedSecretToVault();
    });
    this.root.querySelector("#btn-paste-guard-dismiss")?.addEventListener("click", () => {
      if (this.detectedSecret) {
        this.dismissedSecretValue = this.detectedSecret.value;
        this.detectedSecret = null;
        this.render();
      }
    });

    // Keys / Secret Vault Modal events
    this.root.querySelector("#keys-backdrop")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) {
        this.keysOpen = false;
        this.render();
      }
    });
    this.root.querySelector("#btn-close-keys")?.addEventListener("click", () => {
      this.keysOpen = false;
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-key-slot]").forEach((el) => {
      el.addEventListener("click", () => {
        const slot = el.dataset.keySlot;
        if (!slot) return;
        this.keyDraftName = slot;
        this.render();
        this.root.querySelector<HTMLInputElement>("#key-draft-value")?.focus();
      });
    });
    this.root.querySelector("#btn-save-secret")?.addEventListener("click", () => {
      void this.handleSaveSecretFromModal();
    });
    this.root.querySelectorAll<HTMLInputElement>("[data-toggle-secret]").forEach((el) => {
      el.addEventListener("change", async () => {
        const name = el.dataset.toggleSecret;
        if (!name) return;
        const res = await this.api.toggleSecret(name, el.checked);
        if (!res.ok) {
          this.showToast(res.error ?? "Failed to update secret toggle", true);
        } else {
          this.secrets = res.secrets ?? this.secrets;
          this.showToast(
            el.checked
              ? `$${name} authorized for child processes.`
              : `$${name} disabled for this session.`
          );
        }
        this.render();
      });
    });
    this.root.querySelectorAll<HTMLElement>("[data-delete-secret]").forEach((el) => {
      el.addEventListener("click", async () => {
        const name = el.dataset.deleteSecret;
        if (!name) return;
        const res = await this.api.deleteSecret(name);
        if (!res.ok) {
          this.showToast(res.error ?? "Failed to delete secret", true);
        } else {
          this.secrets = res.secrets ?? [];
          this.showToast(`Deleted $${name} from vault.`);
        }
        this.render();
      });
    });
    this.root.querySelector<HTMLInputElement>("#keys-session-only")?.addEventListener("change", async (e) => {
      const checked = (e.currentTarget as HTMLInputElement).checked;
      if (!this.api.setVaultSessionOnly) return;
      const res = await this.api.setVaultSessionOnly(checked);
      if (res.ok) {
        this.secrets = res.secrets ?? this.secrets;
        this.vaultBackend = res.backend ?? this.vaultBackend;
        this.vaultSessionOnly = Boolean(res.session_only);
        this.showToast(
          checked
            ? "Session-only mode enabled (keys stay in memory only)."
            : "Encrypted IndexedDB persistence enabled."
        );
      }
      this.render();
    });

    this.root.querySelector("#btn-add-deny")?.addEventListener("click", () => {
      const inp = this.root.querySelector<HTMLInputElement>("#new-deny-cmd");
      const val = inp?.value.trim();
      if (!val || !this.settingsDraft) return;
      this.syncSettingsInputsIntoDraft();
      const list = (this.settingsDraft.permissions.deny_patterns ??= []);
      if (!list.includes(val)) list.push(val);
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-remove-deny]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!this.settingsDraft) return;
        this.syncSettingsInputsIntoDraft();
        const idx = Number(el.dataset.removeDeny ?? "-1");
        if (idx >= 0 && this.settingsDraft.permissions.deny_patterns) {
          this.settingsDraft.permissions.deny_patterns.splice(idx, 1);
          this.render();
        }
      });
    });
    this.root.querySelector("#btn-add-ask")?.addEventListener("click", () => {
      const inp = this.root.querySelector<HTMLInputElement>("#new-ask-cmd");
      const val = inp?.value.trim();
      if (!val || !this.settingsDraft) return;
      this.syncSettingsInputsIntoDraft();
      const list = (this.settingsDraft.permissions.ask_patterns ??= []);
      if (!list.includes(val)) list.push(val);
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-remove-ask]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!this.settingsDraft) return;
        this.syncSettingsInputsIntoDraft();
        const idx = Number(el.dataset.removeAsk ?? "-1");
        if (idx >= 0 && this.settingsDraft.permissions.ask_patterns) {
          this.settingsDraft.permissions.ask_patterns.splice(idx, 1);
          this.render();
        }
      });
    });

    this.root.querySelector("#btn-add-allow")?.addEventListener("click", () => {
      const inp = this.root.querySelector<HTMLInputElement>("#new-allow-cmd");
      const val = inp?.value.trim();
      if (!val || !this.settingsDraft) return;
      this.syncSettingsInputsIntoDraft();
      if (!this.settingsDraft.permissions.executing_allowlist.includes(val)) {
        this.settingsDraft.permissions.executing_allowlist.push(val);
      }
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-remove-allow]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!this.settingsDraft) return;
        this.syncSettingsInputsIntoDraft();
        const idx = Number(el.dataset.removeAllow ?? "-1");
        if (idx >= 0) {
          this.settingsDraft.permissions.executing_allowlist.splice(idx, 1);
          this.render();
        }
      });
    });
    this.root.querySelector("#btn-ws-browse")?.addEventListener("click", () => void this.browseWorkspace());
    this.root.querySelector("#btn-ws-apply")?.addEventListener("click", () => {
      const inp = this.root.querySelector<HTMLInputElement>("#ws-path-input");
      const val = inp?.value.trim();
      if (val) void this.switchWorkspace(val);
    });
    this.root.querySelectorAll<HTMLElement>("[data-pick-recent]").forEach((el) => {
      el.addEventListener("click", () => {
        const p = el.dataset.pickRecent;
        if (p) void this.switchWorkspace(p);
      });
    });

    // Templates Modal events
    this.root.querySelector("#templates-backdrop")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) {
        this.templatesOpen = false;
        this.render();
      }
    });
    this.root.querySelector("#btn-close-templates")?.addEventListener("click", () => {
      this.templatesOpen = false;
      this.render();
    });
    this.root.querySelector("#btn-coauthor-template-chat")?.addEventListener("click", () => {
      this.templatesOpen = false;
      this.stageMode = "intent";
      this.composerText =
        "Help me author a reusable parameterized Intent & Guarantee Template for my track. Ask 2-3 clarifying questions on parameters, invariants, Non-Goals, and acceptance checks, then emit a ```template block.";
      this.render();
      this.root.querySelector<HTMLTextAreaElement>("#composer-input")?.focus();
    });
    this.root.querySelector("#btn-new-template")?.addEventListener("click", () => {
      this.tmplDraft = {
        mode: "edit",
        selectedSlug: this.tmplDraft.selectedSlug,
        paramValues: {},
        editSlug: "",
        editTitle: "",
        editTrack: "general",
        editRuntime: "none",
        editDescription: "",
        editBody:
          "# Proposal — {{feature_name}}\n\n" +
          "## Objective\nDescribe the goal for {{feature_name}}.\n\n" +
          "## Invariants\n- Preserve existing public interfaces.\n\n" +
          "## Non-Goals\n- Do not modify `proposal.md`.\n\n" +
          "## Acceptance\n- `{{test_command}}` exits with code 0.\n",
        saving: false,
      };
      this.render();
    });
    this.root.querySelectorAll<HTMLElement>("[data-select-tmpl]").forEach((el) => {
      el.addEventListener("click", () => {
        const slug = el.dataset.selectTmpl ?? "";
        const chosen = this.templates.find((t) => t.slug === slug);
        if (!chosen) return;
        this.tmplDraft.mode = "browse";
        this.tmplDraft.selectedSlug = chosen.slug;
        this.tmplDraft.paramValues = {};
        for (const p of chosen.params) {
          this.tmplDraft.paramValues[p.name] = p.default_value ?? "";
        }
        this.render();
      });
    });
    this.root.querySelectorAll<HTMLInputElement>("[data-tmpl-param]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.tmplParam;
        if (!k) return;
        this.tmplDraft.paramValues[k] = inp.value;
        const selected = this.templates.find((t) => t.slug === this.tmplDraft.selectedSlug);
        const previewBox = this.root.querySelector<HTMLElement>(".tmpl-preview-box");
        if (selected && previewBox) {
          let text = selected.body;
          for (const p of selected.params) {
            const val = (this.tmplDraft.paramValues[p.name] ?? "").trim() || (p.default_value ?? "").trim() || `<${p.name}>`;
            text = text.replace(
              new RegExp(`\\{\\{\\s*${p.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\}\\}`, "g"),
              val
            );
          }
          previewBox.textContent = text;
        }
      });
    });
    this.root.querySelector("#btn-edit-selected-template")?.addEventListener("click", () => {
      const chosen = this.templates.find((t) => t.slug === this.tmplDraft.selectedSlug);
      if (!chosen) return;
      this.tmplDraft = {
        mode: "edit",
        selectedSlug: chosen.slug,
        paramValues: { ...this.tmplDraft.paramValues },
        editSlug: chosen.builtin ? `${chosen.slug}-custom` : chosen.slug,
        editTitle: chosen.builtin ? `${chosen.title} (Custom)` : chosen.title,
        editTrack: chosen.track,
        editRuntime: chosen.runtime === "php-preview" ? "php-preview" : "none",
        editDescription: chosen.description,
        editBody: chosen.body,
        saving: false,
      };
      this.render();
    });
    this.root.querySelector("#btn-delete-selected-template")?.addEventListener("click", async () => {
      const slug = this.tmplDraft.selectedSlug;
      if (!slug) return;
      const res = await this.api.deleteTemplate(slug);
      if (!res.ok) {
        this.showToast(res.error ?? "Failed to delete template", true);
        return;
      }
      this.templates = res.templates ?? [];
      this.tmplDraft.selectedSlug = this.templates[0]?.slug ?? "";
      this.showToast(`Deleted template '${slug}'.`);
      this.render();
    });
    this.root.querySelector("#btn-cancel-edit-template")?.addEventListener("click", () => {
      this.tmplDraft.mode = "browse";
      this.render();
    });
    this.root.querySelector("#btn-save-template")?.addEventListener("click", () => {
      void this.handleSaveTemplate();
    });
    this.root.querySelector("#btn-apply-template")?.addEventListener("click", () => {
      void this.handleApplyTemplate(false);
    });
    this.root.querySelector("#btn-apply-and-push-template")?.addEventListener("click", () => {
      void this.handleApplyTemplate(true);
    });

    // Command Palette events
    this.root.querySelector("#palette-backdrop")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) {
        this.paletteOpen = false;
        this.render();
      }
    });
    const palInp = this.root.querySelector<HTMLInputElement>("#palette-input");
    if (palInp) {
      palInp.addEventListener("input", () => {
        this.paletteQuery = palInp.value;
        this.paletteIndex = 0;
        this.render();
      });
      palInp.addEventListener("keydown", (e) => {
        const q = this.paletteQuery.trim().toLowerCase();
        const list = this.getPaletteCommands().filter((c) => !q || c.title.toLowerCase().includes(q));
        if (e.key === "ArrowDown" && list.length > 0) {
          e.preventDefault();
          this.paletteIndex = (this.paletteIndex + 1) % list.length;
          this.render();
        } else if (e.key === "ArrowUp" && list.length > 0) {
          e.preventDefault();
          this.paletteIndex = (this.paletteIndex - 1 + list.length) % list.length;
          this.render();
        } else if (e.key === "Enter" && list[this.paletteIndex]) {
          e.preventDefault();
          const cmd = list[this.paletteIndex];
          this.paletteOpen = false;
          this.render();
          void cmd?.run();
        }
      });
    }
    this.root.querySelectorAll<HTMLElement>("[data-palette-id]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.paletteId;
        const cmd = this.getPaletteCommands().find((c) => c.id === id);
        this.paletteOpen = false;
        this.render();
        void cmd?.run();
      });
    });
  }
}

const appRoot = document.querySelector<HTMLElement>("#app");
if (appRoot) {
  new ThermalWorkbenchApp(appRoot);
}
