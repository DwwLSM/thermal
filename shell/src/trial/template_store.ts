import type { IntentTemplate, IntentTemplateParam, TemplateRuntimeKind } from "../types";

const DB_NAME = "thermal_templates_v1";
const DB_VERSION = 1;
const STORE_NAME = "templates";
const LS_FALLBACK_KEY = "thermal_templates_fallback_v1";

function humanizeParamLabel(name: string): string {
  return (
    name
      .split(/[_-]+/)
      .filter(Boolean)
      .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
      .join(" ") || name
  );
}

export function sanitizeTemplateSlug(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 64);
}

export function discoverTemplateParams(
  body: string,
  existing: IntentTemplateParam[] = []
): IntentTemplateParam[] {
  const out: IntentTemplateParam[] = [];
  const seen = new Set<string>();
  for (const p of existing) {
    const name = (p.name || "").trim();
    if (!name || seen.has(name)) continue;
    seen.add(name);
    out.push({
      name,
      label: p.label?.trim() || humanizeParamLabel(name),
      default_value: p.default_value ?? "",
      description: p.description ?? "",
    });
  }
  const re = /\{\{\s*([A-Za-z0-9_-]{1,48})\s*\}\}/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(body)) !== null) {
    const name = match[1]!;
    if (seen.has(name)) continue;
    seen.add(name);
    out.push({
      name,
      label: humanizeParamLabel(name),
      default_value: "",
      description: "",
    });
  }
  return out;
}

export function parseTemplateMarkdown(
  raw: string,
  fallbackSlug = ""
): IntentTemplate | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;

  let slug = sanitizeTemplateSlug(fallbackSlug);
  let title = "";
  let description = "";
  let track = "general";
  let runtime: TemplateRuntimeKind = "none";
  let updatedAt = new Date().toISOString();
  const parsedParams: IntentTemplateParam[] = [];
  let body = cleaned;

  const fmMatch = cleaned.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
  if (fmMatch) {
    const fm = fmMatch[1] ?? "";
    body = (fmMatch[2] ?? "").trim();
    for (const line of fm.split(/\r?\n/)) {
      const idx = line.indexOf(":");
      if (idx < 0) continue;
      const key = line.slice(0, idx).trim().toLowerCase();
      const val = line.slice(idx + 1).trim();
      if (key === "slug" && val) slug = sanitizeTemplateSlug(val);
      else if (key === "title") title = val;
      else if (key === "description") description = val;
      else if (key === "track" && val) track = val;
      else if (key === "runtime" && val) runtime = val === "php-preview" ? "php-preview" : "none";
      else if (key === "updated_at" && val) updatedAt = val;
      else if (key === "params" && val) {
        const delim = val.includes("|") ? "|" : ",";
        for (const item of val.split(delim)) {
          const t = item.trim();
          if (!t) continue;
          const eq = t.indexOf("=");
          const name = (eq >= 0 ? t.slice(0, eq) : t).trim();
          const defVal = eq >= 0 ? t.slice(eq + 1).trim() : "";
          if (name) {
            parsedParams.push({
              name,
              label: humanizeParamLabel(name),
              default_value: defVal,
              description: "",
            });
          }
        }
      }
    }
  }

  if (!body) return null;
  if (!title) {
    const firstLine = body.split(/\r?\n/).find((l) => l.trim().length > 0) ?? "";
    title = firstLine.replace(/^#+\s*/, "").trim();
  }
  if (!slug) slug = sanitizeTemplateSlug(title) || "custom-template";
  if (!title) title = slug;

  return {
    slug,
    title,
    description,
    track,
    runtime,
    params: discoverTemplateParams(body, parsedParams),
    body: `${body.trim()}\n`,
    updated_at: updatedAt,
    builtin: false,
  };
}

export function extractTemplateFromReply(reply: string): IntentTemplate | null {
  const m = reply.match(/```(?:template|thermal-template)\s*\r?\n([\s\S]*?)\r?\n```/i);
  if (!m?.[1]) return null;
  return parseTemplateMarkdown(m[1]);
}

export function renderTemplateBody(
  tmpl: IntentTemplate,
  values: Record<string, string>
): string {
  const params = discoverTemplateParams(tmpl.body, tmpl.params);
  let out = tmpl.body;
  for (const p of params) {
    const provided = (values[p.name] ?? "").trim();
    const val = provided || (p.default_value ?? "").trim() || `<${p.name}>`;
    const re = new RegExp(`\\{\\{\\s*${p.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\}\\}`, "g");
    out = out.replace(re, val);
  }
  return out;
}

const BUILTIN_TEMPLATES: IntentTemplate[] = [
  {
    slug: "bugfix-surgical",
    title: "Surgical Bugfix with Regression Guard",
    description:
      "Tightly scoped fix preserving public APIs and proving completion with an automated test command.",
    track: "bugfix",
    runtime: "none",
    builtin: true,
    updated_at: "2026-01-01T00:00:00Z",
    params: [
      { name: "target_symbol", label: "Target Symbol", default_value: "add(a, b)", description: "Function or component to fix" },
      { name: "target_file", label: "Target File", default_value: "src/math.js", description: "Primary file expected to change" },
      { name: "test_command", label: "Verification Command", default_value: "node tests/test_math.js", description: "Command that must exit 0" },
    ],
    body:
      "# Proposal — Fix {{target_symbol}}\n\n" +
      "## Objective\n" +
      "Fix `{{target_symbol}}` in `{{target_file}}` so that `{{test_command}}` passes cleanly.\n\n" +
      "## Invariants\n" +
      "- Preserve existing public function signatures and exports.\n" +
      "- Keep changes minimal and strictly scoped to the verified root cause.\n\n" +
      "## Non-Goals\n" +
      "- Do not modify `proposal.md` or unrelated modules.\n" +
      "- Do not introduce new external runtime dependencies.\n\n" +
      "## Acceptance\n" +
      "- `{{test_command}}` exits with code 0.\n",
  },
  {
    slug: "php-sqlite-webapp",
    title: "Full-Stack PHP + SQLite Web App",
    description:
      "Parameterized PHP + SQLite application with XSS/SQLi invariants, syntax lint, and multi-route UX checks.",
    track: "web-php",
    runtime: "php-preview",
    builtin: true,
    updated_at: "2026-01-01T00:00:00Z",
    params: [
      { name: "app_name", label: "App Name", default_value: "Task Tracker", description: "User-facing application title" },
      { name: "entity", label: "Entity", default_value: "task", description: "Primary database record noun" },
      { name: "routes", label: "Routes", default_value: "/index.php, /about.php", description: "Required pages/routes" },
    ],
    body:
      "# Proposal — {{app_name}}\n\n" +
      "## Objective\n" +
      "Build a clean full-stack PHP + SQLite web application (`{{app_name}}`) managing `{{entity}}` records across routes `{{routes}}`.\n\n" +
      "## Invariants\n" +
      "- Escape all rendered user content with `htmlspecialchars(..., ENT_QUOTES, 'UTF-8')` to prevent XSS.\n" +
      "- Use prepared statements / parameterized SQL queries for all SQLite reads and writes.\n" +
      "- Preserve clean PRG (Post/Redirect/Get) flow and zero PHP notices or JS console errors.\n\n" +
      "## Non-Goals\n" +
      "- Do not modify `proposal.md`.\n" +
      "- Do not require external CDN assets or remote backend servers.\n\n" +
      "## Acceptance\n" +
      "- `php -l` passes with 0 syntax errors across all `.php` files.\n" +
      "- Creating and viewing a `{{entity}}` persists in SQLite with 0 PHP/JS errors.\n",
  },
];

export class BrowserTemplateStore {
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private memoryCache = new Map<string, IntentTemplate>();

  private openDb(): Promise<IDBDatabase | null> {
    if (this.dbPromise) return this.dbPromise;
    if (typeof indexedDB === "undefined") {
      this.dbPromise = Promise.resolve(null);
      return this.dbPromise;
    }
    this.dbPromise = new Promise((resolve) => {
      try {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME, { keyPath: "slug" });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
    return this.dbPromise;
  }

  private loadFallback(): IntentTemplate[] {
    try {
      const raw = window.localStorage.getItem(LS_FALLBACK_KEY);
      if (!raw) return [...this.memoryCache.values()];
      const parsed = JSON.parse(raw) as IntentTemplate[];
      if (!Array.isArray(parsed)) return [...this.memoryCache.values()];
      for (const t of parsed) {
        if (t?.slug) this.memoryCache.set(t.slug, t);
      }
      return parsed;
    } catch {
      return [...this.memoryCache.values()];
    }
  }

  private saveFallback(): void {
    try {
      window.localStorage.setItem(LS_FALLBACK_KEY, JSON.stringify([...this.memoryCache.values()]));
    } catch {
      // Ignore storage quota errors.
    }
  }

  async listAll(): Promise<IntentTemplate[]> {
    let userRows: IntentTemplate[] = [];
    const db = await this.openDb();
    if (!db) {
      userRows = this.loadFallback();
    } else {
      userRows = await new Promise<IntentTemplate[]>((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, "readonly");
          const req = tx.objectStore(STORE_NAME).getAll();
          req.onsuccess = () => {
            const rows = Array.isArray(req.result) ? (req.result as IntentTemplate[]) : [];
            for (const r of rows) {
              if (r?.slug) this.memoryCache.set(r.slug, r);
            }
            resolve(rows);
          };
          req.onerror = () => resolve(this.loadFallback());
        } catch {
          resolve(this.loadFallback());
        }
      });
    }

    const custom = userRows
      .map((t) => ({
        ...t,
        runtime: (t.runtime === "php-preview" ? "php-preview" : "none") as TemplateRuntimeKind,
        builtin: false,
        params: discoverTemplateParams(t.body, t.params),
      }))
      .sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));

    const seen = new Set(custom.map((t) => t.slug));
    const merged: IntentTemplate[] = [...custom];
    for (const b of BUILTIN_TEMPLATES) {
      if (!seen.has(b.slug)) {
        merged.push({ ...b, builtin: true, params: b.params.map((p) => ({ ...p })) });
      }
    }
    return merged;
  }

  async get(slug: string): Promise<IntentTemplate | null> {
    const clean = sanitizeTemplateSlug(slug);
    if (!clean) return null;
    const all = await this.listAll();
    return all.find((t) => t.slug === clean) ?? null;
  }

  async save(input: Partial<IntentTemplate> & { markdown?: string }): Promise<IntentTemplate> {
    let tmpl: IntentTemplate;
    if (typeof input.markdown === "string" && input.markdown.trim()) {
      const parsed = parseTemplateMarkdown(input.markdown, input.slug || "");
      if (!parsed) throw new Error("Unable to parse template markdown");
      tmpl = parsed;
    } else {
      const body = String(input.body ?? "").trim();
      if (!body) throw new Error("Template markdown body cannot be empty");
      const title = String(input.title ?? "").trim() || String(input.slug ?? "").trim() || "Custom Template";
      const slug = sanitizeTemplateSlug(String(input.slug ?? "").trim() || title);
      if (!slug) throw new Error("Template slug must contain letters, digits, '-' or '_'");
      tmpl = {
        slug,
        title,
        description: String(input.description ?? "").trim(),
        track: String(input.track ?? "general").trim() || "general",
        runtime: input.runtime === "php-preview" ? "php-preview" : "none",
        params: discoverTemplateParams(body, Array.isArray(input.params) ? input.params : []),
        body: `${body}\n`,
        updated_at: new Date().toISOString(),
        builtin: false,
      };
    }

    this.memoryCache.set(tmpl.slug, tmpl);
    const db = await this.openDb();
    if (!db) {
      this.saveFallback();
      return tmpl;
    }
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readwrite");
        tx.objectStore(STORE_NAME).put(tmpl);
        tx.oncomplete = () => resolve();
        tx.onerror = () => {
          this.saveFallback();
          resolve();
        };
      } catch {
        this.saveFallback();
        resolve();
      }
    });
    return tmpl;
  }

  async remove(slug: string): Promise<void> {
    const clean = sanitizeTemplateSlug(slug);
    if (!clean) throw new Error("Invalid template slug");
    this.memoryCache.delete(clean);
    const db = await this.openDb();
    if (!db) {
      this.saveFallback();
      return;
    }
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readwrite");
        tx.objectStore(STORE_NAME).delete(clean);
        tx.oncomplete = () => resolve();
        tx.onerror = () => {
          this.saveFallback();
          resolve();
        };
      } catch {
        this.saveFallback();
        resolve();
      }
    });
  }
}
