import { maskSecretPreview, normalizeSecretName } from "../secret_patterns";
import type { SecretMetadata } from "../types";

const VAULT_DB_NAME = "thermal_secret_vault_v1";
const VAULT_DB_VERSION = 1;
const STORE_KEYS = "keys";
const STORE_SECRETS = "secrets";
const MASTER_KEY_ID = "aes_gcm_master_v1";
const SESSION_ONLY_FLAG = "thermal_vault_session_only_v1";

interface EncryptedSecretRow {
  name: string;
  iv: Uint8Array;
  ciphertext: ArrayBuffer;
  masked_preview: string;
  enabled: boolean;
  updated_at: string;
}

interface RedactionPattern {
  needle: string;
  replacement: string;
}

function toBase64(input: string, urlSafe: boolean, pad: boolean): string {
  try {
    const bytes = new TextEncoder().encode(input);
    let binary = "";
    for (let i = 0; i < bytes.length; i++) {
      binary += String.fromCharCode(bytes[i]!);
    }
    let b64 = btoa(binary);
    if (urlSafe) {
      b64 = b64.replace(/\+/g, "-").replace(/\//g, "_");
    }
    if (!pad) {
      b64 = b64.replace(/=+$/g, "");
    }
    return b64;
  } catch {
    return "";
  }
}

export class BrowserSecretVault {
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private sessionOnly = false;
  private memoryEntries = new Map<
    string,
    { name: string; value: string; masked_preview: string; enabled: boolean; updated_at: string }
  >();
  private redactionPatterns: RedactionPattern[] = [];
  private initPromise: Promise<void>;

  constructor() {
    try {
      this.sessionOnly = window.localStorage.getItem(SESSION_ONLY_FLAG) === "1";
    } catch {
      this.sessionOnly = false;
    }
    this.initPromise = this.hydrateRedactionCache();
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (this.dbPromise) return this.dbPromise;
    if (typeof indexedDB === "undefined") {
      this.dbPromise = Promise.resolve(null);
      return this.dbPromise;
    }
    this.dbPromise = new Promise((resolve) => {
      try {
        const req = indexedDB.open(VAULT_DB_NAME, VAULT_DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_KEYS)) {
            db.createObjectStore(STORE_KEYS);
          }
          if (!db.objectStoreNames.contains(STORE_SECRETS)) {
            db.createObjectStore(STORE_SECRETS, { keyPath: "name" });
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

  // Non-extractable AES-GCM-256 CryptoKey stored directly in IndexedDB (survives reloads,
  // zero passphrase prompt, raw key material is never exportable by JavaScript).
  private async getOrCreateMasterKey(db: IDBDatabase): Promise<CryptoKey | null> {
    if (typeof crypto === "undefined" || !crypto.subtle) return null;
    const existing = await new Promise<CryptoKey | null>((resolve) => {
      const tx = db.transaction(STORE_KEYS, "readonly");
      const req = tx.objectStore(STORE_KEYS).get(MASTER_KEY_ID);
      req.onsuccess = () => resolve((req.result as CryptoKey | undefined) ?? null);
      req.onerror = () => resolve(null);
    });
    if (existing) return existing;

    const generated = await crypto.subtle.generateKey(
      { name: "AES-GCM", length: 256 },
      false, // non-extractable!
      ["encrypt", "decrypt"]
    );
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_KEYS, "readwrite");
      tx.objectStore(STORE_KEYS).put(generated, MASTER_KEY_ID);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
    return generated;
  }

  private async readAllEncryptedRows(): Promise<EncryptedSecretRow[]> {
    const db = await this.openDb();
    if (!db) return [];
    return new Promise((resolve) => {
      const tx = db.transaction(STORE_SECRETS, "readonly");
      const req = tx.objectStore(STORE_SECRETS).getAll();
      req.onsuccess = () => resolve((req.result as EncryptedSecretRow[] | undefined) ?? []);
      req.onerror = () => resolve([]);
    });
  }

  private async decryptRowValue(db: IDBDatabase, row: EncryptedSecretRow): Promise<string | null> {
    const key = await this.getOrCreateMasterKey(db);
    if (!key) return null;
    try {
      const plainBuf = await crypto.subtle.decrypt(
        { name: "AES-GCM", iv: row.iv as BufferSource },
        key,
        row.ciphertext
      );
      return new TextDecoder().decode(plainBuf);
    } catch {
      return null;
    }
  }

  private async hydrateRedactionCache(): Promise<void> {
    const pairs: Array<[string, string]> = [];
    if (this.sessionOnly) {
      for (const e of this.memoryEntries.values()) {
        pairs.push([e.name, e.value]);
      }
    } else {
      const db = await this.openDb();
      if (db) {
        const rows = await this.readAllEncryptedRows();
        for (const row of rows) {
          const val = await this.decryptRowValue(db, row);
          if (val) pairs.push([row.name, val]);
        }
      }
      for (const e of this.memoryEntries.values()) {
        pairs.push([e.name, e.value]);
      }
    }
    this.rebuildRedactionPatterns(pairs);
  }

  private rebuildRedactionPatterns(pairs: Array<[string, string]>): void {
    const next: RedactionPattern[] = [];
    const seen = new Set<string>();
    const add = (needle: string, replacement: string) => {
      if (needle.length < 4 || seen.has(needle)) return;
      seen.add(needle);
      next.push({ needle, replacement });
    };
    for (const [name, value] of pairs) {
      if (!name || value.length < 4) continue;
      const tag = `[REDACTED:${name}]`;
      add(value, tag);
      try {
        add(encodeURIComponent(value), tag);
      } catch {
        // Ignore invalid surrogates
      }
      add(toBase64(value, false, true), tag);
      add(toBase64(value, false, false), tag);
      add(toBase64(value, true, false), tag);
    }
    next.sort((a, b) => b.needle.length - a.needle.length);
    this.redactionPatterns = next;
  }

  isSessionOnly(): boolean {
    return this.sessionOnly;
  }

  getBackendLabel(): string {
    return this.sessionOnly
      ? "session-only-memory"
      : "indexeddb-aes-gcm-non-extractable";
  }

  async setSessionOnly(sessionOnly: boolean): Promise<void> {
    await this.initPromise;
    this.sessionOnly = sessionOnly;
    try {
      window.localStorage.setItem(SESSION_ONLY_FLAG, sessionOnly ? "1" : "0");
    } catch {
      // Ignore storage errors
    }
    if (sessionOnly) {
      // Move any persisted secrets into memory and wipe IndexedDB rows for shared-machine hygiene.
      const db = await this.openDb();
      if (db) {
        const rows = await this.readAllEncryptedRows();
        for (const row of rows) {
          const val = await this.decryptRowValue(db, row);
          if (val) {
            this.memoryEntries.set(row.name, {
              name: row.name,
              value: val,
              masked_preview: row.masked_preview,
              enabled: row.enabled,
              updated_at: row.updated_at,
            });
          }
        }
        await new Promise<void>((resolve) => {
          const tx = db.transaction(STORE_SECRETS, "readwrite");
          tx.objectStore(STORE_SECRETS).clear();
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        });
      }
    } else {
      // Persist any in-memory secrets into encrypted IndexedDB.
      const snapshot = [...this.memoryEntries.values()];
      this.memoryEntries.clear();
      for (const item of snapshot) {
        await this.setSecret(item.name, item.value, item.enabled);
      }
    }
    await this.hydrateRedactionCache();
  }

  async listMetadata(): Promise<SecretMetadata[]> {
    await this.initPromise;
    const backend = this.getBackendLabel();
    if (this.sessionOnly) {
      return [...this.memoryEntries.values()].map((e) => ({
        name: e.name,
        masked_preview: e.masked_preview,
        enabled: e.enabled,
        updated_at: e.updated_at,
        storage_backend: backend,
      }));
    }
    const rows = await this.readAllEncryptedRows();
    return rows.map((r) => ({
      name: r.name,
      masked_preview: r.masked_preview,
      enabled: r.enabled,
      updated_at: r.updated_at,
      storage_backend: backend,
    }));
  }

  async setSecret(
    rawName: string,
    value: string,
    enabled = true
  ): Promise<{ ok: boolean; error?: string; secrets?: SecretMetadata[] }> {
    await this.initPromise;
    const name = normalizeSecretName(rawName);
    if (!name) {
      return {
        ok: false,
        error: "Invalid key name (use uppercase letters, digits, underscores, e.g. HF_TOKEN)",
      };
    }
    const trimmedVal = value.trim();
    if (!trimmedVal) {
      return { ok: false, error: "Secret value must be non-empty" };
    }
    const now = new Date().toISOString();
    const masked = maskSecretPreview(trimmedVal);

    if (this.sessionOnly) {
      this.memoryEntries.set(name, {
        name,
        value: trimmedVal,
        masked_preview: masked,
        enabled,
        updated_at: now,
      });
      await this.hydrateRedactionCache();
      return { ok: true, secrets: await this.listMetadata() };
    }

    const db = await this.openDb();
    const key = db ? await this.getOrCreateMasterKey(db) : null;
    if (!db || !key) {
      // Fallback to in-memory if Web Crypto / IndexedDB unavailable
      this.memoryEntries.set(name, {
        name,
        value: trimmedVal,
        masked_preview: masked,
        enabled,
        updated_at: now,
      });
      await this.hydrateRedactionCache();
      return { ok: true, secrets: await this.listMetadata() };
    }

    const iv = crypto.getRandomValues(new Uint8Array(12));
    const ciphertext = await crypto.subtle.encrypt(
      { name: "AES-GCM", iv },
      key,
      new TextEncoder().encode(trimmedVal)
    );
    const row: EncryptedSecretRow = {
      name,
      iv,
      ciphertext,
      masked_preview: masked,
      enabled,
      updated_at: now,
    };

    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_SECRETS, "readwrite");
      tx.objectStore(STORE_SECRETS).put(row);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    await this.hydrateRedactionCache();
    return { ok: true, secrets: await this.listMetadata() };
  }

  async toggleSecret(
    rawName: string,
    enabled: boolean
  ): Promise<{ ok: boolean; error?: string; secrets?: SecretMetadata[] }> {
    await this.initPromise;
    const name = normalizeSecretName(rawName);
    if (!name) return { ok: false, error: "Invalid key name" };

    if (this.sessionOnly) {
      const existing = this.memoryEntries.get(name);
      if (!existing) return { ok: false, error: `Secret not found: ${name}` };
      existing.enabled = enabled;
      return { ok: true, secrets: await this.listMetadata() };
    }

    const db = await this.openDb();
    if (!db) return { ok: false, error: "IndexedDB unavailable" };
    const existing = await new Promise<EncryptedSecretRow | undefined>((resolve) => {
      const tx = db.transaction(STORE_SECRETS, "readonly");
      const req = tx.objectStore(STORE_SECRETS).get(name);
      req.onsuccess = () => resolve(req.result as EncryptedSecretRow | undefined);
      req.onerror = () => resolve(undefined);
    });
    if (!existing) return { ok: false, error: `Secret not found: ${name}` };
    existing.enabled = enabled;
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_SECRETS, "readwrite");
      tx.objectStore(STORE_SECRETS).put(existing);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
    return { ok: true, secrets: await this.listMetadata() };
  }

  async deleteSecret(
    rawName: string
  ): Promise<{ ok: boolean; error?: string; secrets?: SecretMetadata[] }> {
    await this.initPromise;
    const name = normalizeSecretName(rawName);
    if (!name) return { ok: false, error: "Invalid key name" };

    if (this.sessionOnly) {
      this.memoryEntries.delete(name);
      await this.hydrateRedactionCache();
      return { ok: true, secrets: await this.listMetadata() };
    }

    const db = await this.openDb();
    if (db) {
      await new Promise<void>((resolve) => {
        const tx = db.transaction(STORE_SECRETS, "readwrite");
        tx.objectStore(STORE_SECRETS).delete(name);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    }
    this.memoryEntries.delete(name);
    await this.hydrateRedactionCache();
    return { ok: true, secrets: await this.listMetadata() };
  }

  async getAuthorizedNames(): Promise<string[]> {
    const list = await this.listMetadata();
    return list.filter((s) => s.enabled).map((s) => s.name);
  }

  async getAuthorizedPromptHint(): Promise<string> {
    const names = await this.getAuthorizedNames();
    if (names.length === 0) return "";
    return `Available secrets (blind-injected only when authorized; values are never revealed): ${names.join(", ")}`;
  }

  async getAuthorizedEnvMap(): Promise<Record<string, string>> {
    await this.initPromise;
    const out: Record<string, string> = {};
    if (this.sessionOnly) {
      for (const e of this.memoryEntries.values()) {
        if (e.enabled) out[e.name] = e.value;
      }
      return out;
    }
    const db = await this.openDb();
    if (!db) return out;
    const rows = await this.readAllEncryptedRows();
    for (const row of rows) {
      if (!row.enabled) continue;
      const val = await this.decryptRowValue(db, row);
      if (val) out[row.name] = val;
    }
    return out;
  }

  redactString(input: string): string {
    if (!input || this.redactionPatterns.length === 0) return input;
    let out = input;
    for (const p of this.redactionPatterns) {
      if (out.includes(p.needle)) {
        out = out.split(p.needle).join(p.replacement);
      }
    }
    return out;
  }

  redactValue<T>(val: T): T {
    if (this.redactionPatterns.length === 0 || val === null || val === undefined) return val;
    if (typeof val === "string") {
      return this.redactString(val) as unknown as T;
    }
    if (Array.isArray(val)) {
      return val.map((item) => this.redactValue(item)) as unknown as T;
    }
    if (typeof val === "object") {
      const obj = val as Record<string, unknown>;
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(obj)) {
        out[k] = this.redactValue(v);
      }
      return out as T;
    }
    return val;
  }
}
