import type { PhpPreviewStatus } from "../types";

const EMBED_CHANNEL = "pfs-embed";
const EMBED_URL_STORAGE_KEY = "thermal_php_embed_url_v1";

function resolveDefaultEmbedUrl(): string {
  if (typeof window === "undefined") {
    return "https://dwwlsm.github.io/php-flow-studio/#/embed?ns=thermal_trial";
  }
  const winOverride = (window as unknown as Record<string, unknown>).__THERMAL_PHP_EMBED_URL__;
  if (typeof winOverride === "string" && winOverride.trim()) {
    return winOverride.trim();
  }
  try {
    const qs = new URLSearchParams(window.location.search).get("php_embed_url");
    if (qs && qs.trim()) return qs.trim();
  } catch {
    // ignore
  }
  try {
    const saved = window.localStorage.getItem(EMBED_URL_STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim();
  } catch {
    // ignore
  }
  const host = window.location.hostname;
  if (host === "dwwlsm.github.io") {
    return "https://dwwlsm.github.io/php-flow-studio/#/embed?ns=thermal_trial";
  }
  const origin = encodeURIComponent(window.location.origin);
  return new URL(`php-embed/index.html#/embed?ns=thermal_trial&allowOrigin=${origin}`, window.location.href).href;
}

function shouldSyncPath(rawPath: string): boolean {
  const norm = rawPath.replace(/\\/g, "/").replace(/^\/+/, "");
  const lower = norm.toLowerCase();
  if (!norm) return false;
  if (lower === "proposal.md" || lower === "plan.md") return false;
  if (lower === ".git" || lower.startsWith(".git/") || lower.includes("/.git/")) return false;
  if (lower === ".thermal" || lower.startsWith(".thermal/") || lower.includes("/.thermal/")) return false;
  return true;
}

/**
 * Trial-only persistent bridge to PHP Flow Studio's `#/embed` runtime.
 *
 * Security / Secret Isolation:
 * - Only workspace VFS source files are synced; BrowserSecretVault secrets are NEVER synced.
 * - PHP Flow Studio `#/embed` renders user PHP/HTML/JS output inside a nested opaque-origin
 *   `<iframe srcDoc sandbox="allow-scripts allow-forms">` (no `allow-same-origin`), so user
 *   scripts cannot access Thermal's DOM, localStorage, cookies, or IndexedDB Secret Vault.
 * - Mounted in a persistent `document.body` overlay layer aligned to `#php-preview-host` so
 *   `main.ts` re-renders never reload PHP-Wasm.
 */
export class PhpPreviewBridge {
  private embedUrl: string;
  private layerEl: HTMLDivElement | null = null;
  private iframeEl: HTMLIFrameElement | null = null;
  private readyPromise: Promise<void> | null = null;
  private resolveReady: (() => void) | null = null;
  private rpcSeq = 1;
  private pending = new Map<
    string,
    { resolve: (v: unknown) => void; reject: (e: Error) => void; timer: number }
  >();
  private listeners = new Set<(status: PhpPreviewStatus) => void>();
  private messageListenerBound = false;
  private activated = false;

  private status: PhpPreviewStatus = {
    ready: false,
    loading: false,
    url: "/index.php",
    status: 0,
    title: "",
    phpErrorCount: 0,
    consoleErrorCount: 0,
    sqlCount: 0,
    embedUrl: "",
  };

  constructor() {
    this.embedUrl = resolveDefaultEmbedUrl();
    this.status.embedUrl = this.embedUrl;
  }

  getStatus(): PhpPreviewStatus {
    return { ...this.status };
  }

  subscribe(cb: (status: PhpPreviewStatus) => void): () => void {
    this.listeners.add(cb);
    cb(this.getStatus());
    return () => {
      this.listeners.delete(cb);
    };
  }

  private notify(): void {
    const snap = this.getStatus();
    for (const cb of this.listeners) {
      cb(snap);
    }
  }

  setEmbedUrl(url: string): void {
    const clean = url.trim();
    if (!clean || clean === this.embedUrl) return;
    this.embedUrl = clean;
    this.status.embedUrl = clean;
    try {
      window.localStorage.setItem(EMBED_URL_STORAGE_KEY, clean);
    } catch {
      // ignore
    }
    this.teardownIframe();
    this.notify();
  }

  private teardownIframe(): void {
    for (const [, p] of this.pending) {
      window.clearTimeout(p.timer);
      p.reject(new Error("PHP preview iframe reset"));
    }
    this.pending.clear();
    if (this.iframeEl) {
      this.iframeEl.remove();
      this.iframeEl = null;
    }
    this.readyPromise = null;
    this.resolveReady = null;
    this.activated = false;
    this.status = {
      ...this.status,
      ready: false,
      loading: false,
    };
  }

  private ensureMessageListener(): void {
    if (this.messageListenerBound || typeof window === "undefined") return;
    this.messageListenerBound = true;
    window.addEventListener("message", (ev: MessageEvent) => {
      if (!this.iframeEl || ev.source !== this.iframeEl.contentWindow) return;
      const data = ev.data;
      if (!data || typeof data !== "object") return;
      const msg = data as Record<string, unknown>;
      if (msg.channel !== EMBED_CHANNEL) return;

      if (typeof msg.event === "string") {
        if (msg.event === "ready") {
          this.status.ready = true;
          this.status.loading = false;
          this.resolveReady?.();
          this.resolveReady = null;
          this.notify();
        } else if (msg.event === "navigated") {
          this.status = {
            ...this.status,
            url: typeof msg.url === "string" ? msg.url : this.status.url,
            status: typeof msg.status === "number" ? msg.status : this.status.status,
            title: typeof msg.title === "string" ? msg.title : this.status.title,
            phpErrorCount: typeof msg.phpErrorCount === "number" ? msg.phpErrorCount : this.status.phpErrorCount,
            consoleErrorCount:
              typeof msg.consoleErrorCount === "number" ? msg.consoleErrorCount : this.status.consoleErrorCount,
            sqlCount: typeof msg.sqlCount === "number" ? msg.sqlCount : this.status.sqlCount,
          };
          this.notify();
        } else if (msg.event === "console") {
          const level = String(msg.level || "");
          if (level === "error" || level === "pageerror") {
            this.status.consoleErrorCount += 1;
            this.notify();
          }
        }
        return;
      }

      if (typeof msg.id === "string" && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id)!;
        this.pending.delete(msg.id);
        window.clearTimeout(entry.timer);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          entry.reject(new Error(String(msg.error || "PHP embed RPC failed")));
        }
      }
    });
  }

  private ensureLayer(): HTMLDivElement {
    if (this.layerEl && document.body.contains(this.layerEl)) return this.layerEl;
    const div = document.createElement("div");
    div.id = "thermal-php-preview-layer";
    div.style.position = "fixed";
    div.style.left = "-9999px";
    div.style.top = "-9999px";
    div.style.width = "1px";
    div.style.height = "1px";
    div.style.visibility = "hidden";
    div.style.zIndex = "20";
    div.style.overflow = "hidden";
    div.style.background = "#0b1020";
    document.body.appendChild(div);
    this.layerEl = div;
    return div;
  }

  async ensureMounted(timeoutMs = 20000): Promise<void> {
    if (typeof window === "undefined" || typeof document === "undefined") {
      throw new Error("PHP Preview Bridge requires a browser DOM");
    }
    this.ensureMessageListener();
    if (this.iframeEl && this.status.ready) return;
    if (this.readyPromise) return this.readyPromise;

    const layer = this.ensureLayer();
    this.status.loading = true;
    this.status.error = undefined;
    this.notify();

    this.readyPromise = new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        if (!this.status.ready) {
          this.status.loading = false;
          this.status.error = `PHP Flow Studio #/embed did not signal ready within ${timeoutMs}ms (${this.embedUrl})`;
          this.notify();
          this.readyPromise = null;
          reject(new Error(this.status.error));
        }
      }, timeoutMs);

      this.resolveReady = () => {
        window.clearTimeout(timer);
        resolve();
      };

      const iframe = document.createElement("iframe");
      iframe.id = "thermal-php-embed-iframe";
      iframe.title = "PHP Flow Studio Live Preview";
      iframe.src = this.embedUrl;
      iframe.style.border = "0";
      iframe.style.width = "100%";
      iframe.style.height = "100%";
      iframe.style.display = "block";
      layer.innerHTML = "";
      layer.appendChild(iframe);
      this.iframeEl = iframe;
    });

    await this.readyPromise;
    if (!this.activated) {
      await this.callRaw("project.activate", { namespace: "thermal_trial" }, 30000);
      this.activated = true;
    }
  }

  /**
   * Aligns the persistent `#/embed` iframe directly over the Inspector's
   * `#php-preview-host` slot without moving the iframe in the DOM (zero reload).
   */
  positionOverHost(hostEl: HTMLElement | null): void {
    if (!hostEl) {
      if (this.layerEl) {
        this.layerEl.style.visibility = "hidden";
        this.layerEl.style.left = "-9999px";
        this.layerEl.style.top = "-9999px";
        this.layerEl.style.width = "1px";
        this.layerEl.style.height = "1px";
      }
      return;
    }
    const layer = this.ensureLayer();
    const rect = hostEl.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) {
      layer.style.visibility = "hidden";
      return;
    }
    layer.style.left = `${Math.round(rect.left)}px`;
    layer.style.top = `${Math.round(rect.top)}px`;
    layer.style.width = `${Math.round(rect.width)}px`;
    layer.style.height = `${Math.round(rect.height)}px`;
    layer.style.visibility = "visible";
    if (!this.iframeEl) {
      void this.ensureMounted().catch(() => {
        // Error already recorded in status
      });
    }
  }

  private async callRaw<T = unknown>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 30000
  ): Promise<T> {
    const win = this.iframeEl?.contentWindow;
    if (!win) throw new Error("PHP preview iframe window is unavailable");
    const id = `t_${this.rpcSeq++}`;
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`PHP embed RPC "${method}" timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
        timer,
      });
      win.postMessage({ channel: EMBED_CHANNEL, id, method, params }, "*");
    });
  }

  async call<T = unknown>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 30000
  ): Promise<T> {
    await this.ensureMounted();
    return this.callRaw<T>(method, params, timeoutMs);
  }

  async syncVfsFiles(vfsFiles: Record<string, string>): Promise<{ ok: boolean; count: number; paths: string[] }> {
    const filtered: Record<string, string> = {};
    for (const [k, v] of Object.entries(vfsFiles)) {
      if (!shouldSyncPath(k)) continue;
      const slashPath = k.startsWith("/") ? k : "/" + k;
      filtered[slashPath] = v;
    }
    return this.call<{ ok: boolean; count: number; paths: string[] }>("files.sync", {
      files: filtered,
      replace: true,
    });
  }

  async lint(vfsFiles: Record<string, string>, path?: string): Promise<Record<string, unknown>> {
    await this.syncVfsFiles(vfsFiles);
    return this.call<Record<string, unknown>>("php.lint", path ? { path } : {}, 45000);
  }

  async request(
    vfsFiles: Record<string, string>,
    opts: { method?: string; path: string; post?: [string, string][] }
  ): Promise<Record<string, unknown>> {
    await this.syncVfsFiles(vfsFiles);
    return this.call<Record<string, unknown>>("php.request", opts as unknown as Record<string, unknown>);
  }

  async inspectDb(): Promise<unknown> {
    return this.call("db.inspect");
  }

  async runSql(sql: string, dbId?: string): Promise<Record<string, unknown>> {
    return this.call<Record<string, unknown>>("db.runSql", dbId ? { sql, dbId } : { sql });
  }

  async resetDb(): Promise<Record<string, unknown>> {
    const res = await this.call<Record<string, unknown>>("db.reset");
    this.status.sqlCount = 0;
    this.notify();
    return res;
  }

  async goto(
    vfsFiles: Record<string, string>,
    opts: { url?: string; method?: string; post?: [string, string][] } = {}
  ): Promise<Record<string, unknown>> {
    await this.syncVfsFiles(vfsFiles);
    const snap = await this.call<Record<string, unknown>>("browser.goto", {
      url: opts.url || this.status.url || "/index.php",
      method: opts.method || "GET",
      ...(opts.post ? { post: opts.post } : {}),
    });
    this.updateStatusFromSnapshot(snap);
    return snap;
  }

  async click(selector: string): Promise<Record<string, unknown>> {
    const res = await this.call<Record<string, unknown>>("browser.click", { selector });
    if (res.snapshot && typeof res.snapshot === "object") {
      this.updateStatusFromSnapshot(res.snapshot as Record<string, unknown>);
    }
    return res;
  }

  async fill(selector: string, value: string): Promise<Record<string, unknown>> {
    return this.call<Record<string, unknown>>("browser.fill", { selector, value });
  }

  async submit(selector?: string): Promise<Record<string, unknown>> {
    const res = await this.call<Record<string, unknown>>("browser.submit", selector ? { selector } : {});
    if (res.snapshot && typeof res.snapshot === "object") {
      this.updateStatusFromSnapshot(res.snapshot as Record<string, unknown>);
    }
    return res;
  }

  async snapshot(opts?: { includeHtml?: boolean }): Promise<Record<string, unknown>> {
    const snap = await this.call<Record<string, unknown>>("browser.snapshot", (opts ?? {}) as Record<string, unknown>);
    this.updateStatusFromSnapshot(snap);
    return snap;
  }

  async evalInPreview(expression: string): Promise<Record<string, unknown>> {
    return this.call<Record<string, unknown>>("browser.eval", { expression });
  }

  private updateStatusFromSnapshot(snap: Record<string, unknown>): void {
    const phpErrors = Array.isArray(snap.phpErrors) ? snap.phpErrors.length : this.status.phpErrorCount;
    const consoleErrs = Array.isArray(snap.consoleErrors) ? snap.consoleErrors.length : 0;
    const pageErrs = Array.isArray(snap.pageErrors) ? snap.pageErrors.length : 0;
    const sqlQueries = Array.isArray(snap.sqlQueries) ? snap.sqlQueries.length : this.status.sqlCount;
    this.status = {
      ...this.status,
      url: typeof snap.url === "string" ? snap.url : this.status.url,
      status: typeof snap.status === "number" ? snap.status : this.status.status,
      title: typeof snap.title === "string" ? snap.title : this.status.title,
      phpErrorCount: phpErrors,
      consoleErrorCount: consoleErrs + pageErrs,
      sqlCount: sqlQueries,
    };
    this.notify();
  }
}
