import type { VirtualFileEntry } from "../backend";

export const DEFAULT_TRIAL_PROPOSAL = `# Proposal

## Objective
Fix \`add(a, b)\` in \`src/math.js\` so \`node tests/test_math.js\` passes cleanly (exit code 0).

## Invariants
- Preserve \`clamp\` and \`formatSum\` signatures and existing behavior.
- Keep all changes minimal and scoped to the approved allowlist.

## Non-Goals
- Do not modify \`proposal.md\` or rewrite unrelated modules.
`;

export function createStarterFiles(conflictScenario = false): Map<string, string> {
  const files = new Map<string, string>();
  files.set(
    "README.md",
    `# starter-calc (Thermal Web Workbench)\n\n` +
      `A small JavaScript utility project with a deliberate bug in \`add(a, b)\`.\n` +
      `Run \`node tests/test_math.js\` via Thermal's sandboxed Web Worker runner to verify fixes.\n`
  );
  files.set(
    "src/normalize.js",
    conflictScenario
      ? `export function normalize(value) {\n  // Premise bug: multiplies by 0 instead of preserving numeric value\n  return Number(value) * 0;\n}\n`
      : `export function normalize(value) {\n  return Number(value);\n}\n`
  );
  files.set(
    "src/math.js",
    `import { normalize } from "./normalize.js";\n\n` +
      `export function add(a, b) {\n` +
      `  return normalize(a) - normalize(b);\n` +
      `}\n\n` +
      `export function clamp(value, min, max) {\n` +
      `  return Math.min(max, Math.max(min, Number(value)));\n` +
      `}\n`
  );
  files.set(
    "src/format.js",
    `import { add } from "./math.js";\n\n` +
      `export function formatSum(a, b) {\n` +
      `  return \`\${a} + \${b} = \${add(a, b)}\`;\n` +
      `}\n`
  );
  files.set(
    "tests/test_math.js",
    `import { add, clamp } from "../src/math.js";\n` +
      `import { formatSum } from "../src/format.js";\n\n` +
      `assert.strictEqual(add(2, 3), 5, "add(2, 3) should equal 5");\n` +
      `assert.strictEqual(add(-1, 4), 3, "add(-1, 4) should equal 3");\n` +
      `assert.strictEqual(clamp(15, 0, 10), 10, "clamp(15, 0, 10) should equal 10");\n` +
      `assert.strictEqual(formatSum(2, 3), "2 + 3 = 5", "formatSum should render 2 + 3 = 5");\n` +
      `console.log("test_math PASSED (4/4 assertions)");\n`
  );
  files.set("proposal.md", DEFAULT_TRIAL_PROPOSAL);
  return files;
}

export function normalizeVfsPath(raw: string): string | null {
  if (!raw || raw.trim().length === 0) return null;
  const cleaned = raw.trim().replace(/\\/g, "/");
  if (cleaned.startsWith("/") || /^[a-zA-Z]:/.test(cleaned)) {
    return null;
  }
  const parts = cleaned.split("/");
  const stack: string[] = [];
  for (const part of parts) {
    if (!part || part === ".") continue;
    if (part === "..") return null; // Reject workspace escape
    stack.push(part);
  }
  return stack.length > 0 ? stack.join("/") : null;
}

export function computeFileUnifiedDiff(
  path: string,
  before: string | undefined,
  after: string | undefined
): string {
  if (before === after) return "";
  const oldLines = before !== undefined ? before.split("\n") : [];
  const newLines = after !== undefined ? after.split("\n") : [];
  const headerOld = before === undefined ? "/dev/null" : `a/${path}`;
  const headerNew = after === undefined ? "/dev/null" : `b/${path}`;
  const lines: string[] = [
    `--- ${headerOld}`,
    `+++ ${headerNew}`,
    `@@ -1,${oldLines.length} +1,${newLines.length} @@`,
  ];

  const maxLen = Math.max(oldLines.length, newLines.length);
  for (let i = 0; i < maxLen; i++) {
    const o = oldLines[i];
    const n = newLines[i];
    if (o === n) {
      if (o !== undefined) lines.push(` ${o}`);
    } else {
      if (o !== undefined) lines.push(`-${o}`);
      if (n !== undefined) lines.push(`+${n}`);
    }
  }
  return lines.join("\n");
}

const SKIP_DIRS = new Set([".git", "node_modules", "build", "dist", ".vite", "runs", "target", ".next"]);
const MAX_LOCAL_FILES = 250;
const MAX_LOCAL_BYTES = 512_000;

async function readDirectoryHandle(rootHandle: FileSystemDirectoryHandle): Promise<Map<string, string>> {
  const loaded = new Map<string, string>();
  async function walk(dir: FileSystemDirectoryHandle, prefix: string): Promise<void> {
    const iter = (dir as unknown as {
      entries: () => AsyncIterable<[string, FileSystemHandle]>;
    }).entries();
    for await (const [entryName, handle] of iter) {
      if (loaded.size >= MAX_LOCAL_FILES) return;
      const rel = prefix ? `${prefix}/${entryName}` : entryName;
      if (handle.kind === "directory") {
        if (SKIP_DIRS.has(entryName)) continue;
        await walk(handle as FileSystemDirectoryHandle, rel);
      } else {
        try {
          const file = await (handle as FileSystemFileHandle).getFile();
          if (file.size > MAX_LOCAL_BYTES) continue;
          const text = await file.text();
          if (text.includes("\0")) continue;
          loaded.set(rel, text);
        } catch {
          // Skip unreadable files
        }
      }
    }
  }
  await walk(rootHandle, "");
  return loaded;
}

async function writeToDirectoryHandle(
  rootHandle: FileSystemDirectoryHandle,
  relPath: string,
  content: string
): Promise<void> {
  const parts = relPath.split("/").filter(Boolean);
  if (parts.length === 0) return;
  let dir = rootHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    dir = await dir.getDirectoryHandle(parts[i]!, { create: true });
  }
  const fileHandle = await dir.getFileHandle(parts[parts.length - 1]!, { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(content);
  await writable.close();
}

async function deleteFromDirectoryHandle(
  rootHandle: FileSystemDirectoryHandle,
  relPath: string
): Promise<void> {
  const parts = relPath.split("/").filter(Boolean);
  if (parts.length === 0) return;
  let dir = rootHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    try {
      dir = await dir.getDirectoryHandle(parts[i]!, { create: false });
    } catch {
      return;
    }
  }
  try {
    await dir.removeEntry(parts[parts.length - 1]!);
  } catch {
    // Ignore if already absent
  }
}

export class VirtualWorkspace {
  name: string;
  private files: Map<string, string>;
  private baseline: Map<string, string>;
  private hasBaseline = false;
  private dirHandle: FileSystemDirectoryHandle | null = null;
  private readWriteEnabled = false;

  constructor(name = "vfs://starter-calc", conflictScenario = false) {
    this.name = name;
    this.files = createStarterFiles(conflictScenario);
    this.baseline = new Map(this.files);
    this.hasBaseline = true;
  }

  isDiskBacked(): boolean {
    return this.dirHandle !== null;
  }

  isReadWriteDisk(): boolean {
    return this.dirHandle !== null && this.readWriteEnabled;
  }

  resetToStarter(conflictScenario = false): void {
    this.dirHandle = null;
    this.readWriteEnabled = false;
    this.name = conflictScenario ? "vfs://starter-calc-conflict" : "vfs://starter-calc";
    this.files = createStarterFiles(conflictScenario);
    this.baseline = new Map(this.files);
    this.hasBaseline = true;
  }

  loadFiles(
    name: string,
    nextFiles: Map<string, string>,
    dirHandle: FileSystemDirectoryHandle | null = null,
    readWrite = false
  ): void {
    this.name = name;
    this.dirHandle = dirHandle;
    this.readWriteEnabled = Boolean(dirHandle && readWrite);
    this.files = new Map(nextFiles);
    this.baseline = new Map(nextFiles);
    this.hasBaseline = true;
  }

  async refreshFromDisk(): Promise<boolean> {
    if (!this.dirHandle) return false;
    try {
      const next = await readDirectoryHandle(this.dirHandle);
      this.files = next;
      return true;
    } catch {
      return false;
    }
  }

  exists(rawPath: string): boolean {
    const norm = normalizeVfsPath(rawPath);
    return norm !== null && this.files.has(norm);
  }

  read(rawPath: string): string | null {
    const norm = normalizeVfsPath(rawPath);
    if (!norm) return null;
    return this.files.has(norm) ? (this.files.get(norm) ?? "") : null;
  }

  write(rawPath: string, content: string): boolean {
    const norm = normalizeVfsPath(rawPath);
    if (!norm) return false;
    this.files.set(norm, content);
    if (this.dirHandle && this.readWriteEnabled) {
      void writeToDirectoryHandle(this.dirHandle, norm, content).catch(() => {});
    }
    return true;
  }

  async writeAndSync(rawPath: string, content: string): Promise<{ ok: boolean; error?: string }> {
    const norm = normalizeVfsPath(rawPath);
    if (!norm) return { ok: false, error: `Invalid workspace path: ${rawPath}` };
    this.files.set(norm, content);
    if (this.dirHandle && this.readWriteEnabled) {
      try {
        await writeToDirectoryHandle(this.dirHandle, norm, content);
      } catch (err) {
        return {
          ok: false,
          error: `Local folder write failed for '${norm}': ${err instanceof Error ? err.message : String(err)}`,
        };
      }
    }
    return { ok: true };
  }

  entries(): VirtualFileEntry[] {
    const encoder = new TextEncoder();
    return [...this.files.keys()].sort().map((path) => {
      const content = this.files.get(path) ?? "";
      const base = this.baseline.get(path);
      return {
        path,
        bytes: encoder.encode(content).length,
        modified: base !== content,
      };
    });
  }

  snapshotAll(): Map<string, string> {
    return new Map(this.files);
  }

  takeBaselineSnapshot(): void {
    this.baseline = new Map(this.files);
    this.hasBaseline = true;
  }

  canRollback(): boolean {
    return this.hasBaseline;
  }

  isClean(): boolean {
    if (this.files.size !== this.baseline.size) return false;
    for (const [k, v] of this.files.entries()) {
      if (this.baseline.get(k) !== v) return false;
    }
    return true;
  }

  rollback(): boolean {
    if (!this.hasBaseline) return false;
    this.files = new Map(this.baseline);
    return true;
  }

  async rollbackAsync(): Promise<boolean> {
    if (!this.hasBaseline) return false;
    const currentPaths = new Set(this.files.keys());
    const baselinePaths = new Set(this.baseline.keys());
    if (this.dirHandle && this.readWriteEnabled) {
      // Remove newly created files not in baseline
      for (const p of currentPaths) {
        if (!baselinePaths.has(p)) {
          await deleteFromDirectoryHandle(this.dirHandle, p);
        }
      }
      // Restore modified or deleted baseline files
      for (const [p, baseContent] of this.baseline.entries()) {
        if (this.files.get(p) !== baseContent) {
          await writeToDirectoryHandle(this.dirHandle, p, baseContent);
        }
      }
    }
    this.files = new Map(this.baseline);
    return true;
  }

  unifiedDiff(): string {
    const allPaths = new Set<string>([...this.baseline.keys(), ...this.files.keys()]);
    const chunks: string[] = [];
    for (const path of [...allPaths].sort()) {
      const chunk = computeFileUnifiedDiff(path, this.baseline.get(path), this.files.get(path));
      if (chunk) chunks.push(chunk);
    }
    return chunks.join("\n\n");
  }
}

export async function pickLocalDirectoryIntoVfs(): Promise<{
  supported: boolean;
  cancelled: boolean;
  name?: string;
  files?: Map<string, string>;
  dirHandle?: FileSystemDirectoryHandle;
  readWrite?: boolean;
  error?: string;
}> {
  const picker = (window as unknown as {
    showDirectoryPicker?: (opts?: { mode?: "read" | "readwrite" }) => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;

  if (typeof picker !== "function") {
    return {
      supported: false,
      cancelled: false,
      error:
        "Local Folder Access (showDirectoryPicker) requires Chromium/Chrome/Edge. Using in-memory starter workspace (or connect Local Engine in Settings).",
    };
  }

  try {
    let readWrite = true;
    let rootHandle: FileSystemDirectoryHandle;
    try {
      rootHandle = await picker({ mode: "readwrite" });
    } catch (rwErr) {
      if (rwErr instanceof DOMException && rwErr.name === "AbortError") {
        return { supported: true, cancelled: true };
      }
      // Fallback to read-only if browser rejects readwrite mode
      readWrite = false;
      rootHandle = await picker({ mode: "read" });
    }

    const loaded = await readDirectoryHandle(rootHandle);
    return {
      supported: true,
      cancelled: false,
      name: `local://${rootHandle.name}`,
      files: loaded,
      dirHandle: rootHandle,
      readWrite,
    };
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      return { supported: true, cancelled: true };
    }
    return {
      supported: true,
      cancelled: false,
      error: err instanceof Error ? err.message : "Failed to open local folder",
    };
  }
}
