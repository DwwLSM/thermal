import type {
  DeliveryReport,
  EventRecord,
  IntentAuditState,
  IntentChatMessage,
  PreFilterState,
  EscalationReport,
  TemplateRuntimeKind,
} from "../types";

export interface PersistedSession {
  id: string;
  title: string;
  workspace_path: string;
  updated_at: string;
  phase: string;
  tier: "L1" | "L2";
  status_message: string;
  proposal_md: string;
  plan_md: string;
  active_runtime?: TemplateRuntimeKind;
  plan_rejections: number;
  conflict_demo: boolean;
  intent_messages: IntentChatMessage[];
  events: EventRecord[];
  seq: number;
  prefilter?: PreFilterState;
  intent_audit?: IntentAuditState;
  escalation?: EscalationReport;
  delivery_report?: DeliveryReport;
}

const DB_NAME = "thermal_workbench_v1";
const DB_VERSION = 1;
const STORE_NAME = "sessions";
const LS_FALLBACK_KEY = "thermal_sessions_fallback_v1";
const LS_ACTIVE_KEY = "thermal_active_session_v1";

export class BrowserSessionStore {
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private memoryCache = new Map<string, PersistedSession>();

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
            db.createObjectStore(STORE_NAME, { keyPath: "id" });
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

  getActiveSessionId(): string | null {
    try {
      return window.localStorage.getItem(LS_ACTIVE_KEY);
    } catch {
      return null;
    }
  }

  setActiveSessionId(id: string): void {
    try {
      window.localStorage.setItem(LS_ACTIVE_KEY, id);
    } catch {
      // Ignore storage quota / private mode errors.
    }
  }

  private loadFallbackAll(): PersistedSession[] {
    try {
      const raw = window.localStorage.getItem(LS_FALLBACK_KEY);
      if (!raw) return [...this.memoryCache.values()];
      const parsed = JSON.parse(raw) as PersistedSession[];
      if (!Array.isArray(parsed)) return [...this.memoryCache.values()];
      for (const s of parsed) {
        if (s?.id) this.memoryCache.set(s.id, s);
      }
      return parsed;
    } catch {
      return [...this.memoryCache.values()];
    }
  }

  private saveFallbackAll(): void {
    try {
      const list = [...this.memoryCache.values()]
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
        .slice(0, 30);
      window.localStorage.setItem(LS_FALLBACK_KEY, JSON.stringify(list));
    } catch {
      // Ignore storage quota errors.
    }
  }

  async listAll(): Promise<PersistedSession[]> {
    const db = await this.openDb();
    if (!db) {
      return this.loadFallbackAll().sort((a, b) => b.updated_at.localeCompare(a.updated_at));
    }
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readonly");
        const store = tx.objectStore(STORE_NAME);
        const req = store.getAll();
        req.onsuccess = () => {
          const rows = Array.isArray(req.result) ? (req.result as PersistedSession[]) : [];
          for (const r of rows) {
            if (r?.id) this.memoryCache.set(r.id, r);
          }
          rows.sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
          resolve(rows);
        };
        req.onerror = () => resolve(this.loadFallbackAll());
      } catch {
        resolve(this.loadFallbackAll());
      }
    });
  }

  async get(id: string): Promise<PersistedSession | null> {
    if (this.memoryCache.has(id)) {
      return this.memoryCache.get(id) ?? null;
    }
    const db = await this.openDb();
    if (!db) {
      return this.loadFallbackAll().find((s) => s.id === id) ?? null;
    }
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readonly");
        const req = tx.objectStore(STORE_NAME).get(id);
        req.onsuccess = () => {
          const rec = (req.result as PersistedSession | undefined) ?? null;
          if (rec) this.memoryCache.set(rec.id, rec);
          resolve(rec);
        };
        req.onerror = () => resolve(this.memoryCache.get(id) ?? null);
      } catch {
        resolve(this.memoryCache.get(id) ?? null);
      }
    });
  }

  async put(session: PersistedSession): Promise<void> {
    const cloned: PersistedSession = {
      ...session,
      intent_messages: [...session.intent_messages],
      events: [...session.events],
    };
    this.memoryCache.set(cloned.id, cloned);
    const db = await this.openDb();
    if (!db) {
      this.saveFallbackAll();
      return;
    }
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readwrite");
        tx.objectStore(STORE_NAME).put(cloned);
        tx.oncomplete = () => resolve();
        tx.onerror = () => {
          this.saveFallbackAll();
          resolve();
        };
      } catch {
        this.saveFallbackAll();
        resolve();
      }
    });
  }

  async remove(id: string): Promise<void> {
    this.memoryCache.delete(id);
    const db = await this.openDb();
    if (!db) {
      this.saveFallbackAll();
      return;
    }
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, "readwrite");
        tx.objectStore(STORE_NAME).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => {
          this.saveFallbackAll();
          resolve();
        };
      } catch {
        this.saveFallbackAll();
        resolve();
      }
    });
  }
}
