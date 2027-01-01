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
    `# starter-calc (Thermal Browser Trial Workspace)\n\n` +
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

function computeFileUnifiedDiff(path: string, before: string | undefined, after: string | undefined): string {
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

export class VirtualWorkspace {
  name: string;
  private files: Map<string, string>;
  private baseline: Map<string, string>;
  private hasBaseline = false;

  constructor(name = "vfs://starter-calc", conflictScenario = false) {
    this.name = name;
    this.files = createStarterFiles(conflictScenario);
    this.baseline = new Map(this.files);
    this.hasBaseline = true;
  }

  resetToStarter(conflictScenario = false): void {
    this.name = conflictScenario ? "vfs://starter-calc-conflict" : "vfs://starter-calc";
    this.files = createStarterFiles(conflictScenario);
    this.baseline = new Map(this.files);
    this.hasBaseline = true;
  }

  loadFiles(name: string, nextFiles: Map<string, string>): void {
    this.name = name;
    this.files = new Map(nextFiles);
    this.baseline = new Map(nextFiles);
    this.hasBaseline = true;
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
    return true;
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
  error?: string;
}> {
  const picker = (window as unknown as {
    showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;

  if (typeof picker !== "function") {
    return {
      supported: false,
      cancelled: false,
      error:
        "Browser folder picker (File System Access API) is supported in Chromium browsers. Using built-in in-memory starter workspace.",
    };
  }

  try {
    const rootHandle = await picker();
    const loaded = new Map<string, string>();
    const SKIP_DIRS = new Set([".git", "node_modules", "build", "dist", ".vite", "runs"]);
    const MAX_FILES = 80;
    const MAX_BYTES = 200_000;

    async function walk(dir: FileSystemDirectoryHandle, prefix: string): Promise<void> {
      const iter = (dir as unknown as {
        entries: () => AsyncIterable<[string, FileSystemHandle]>;
      }).entries();
      for await (const [entryName, handle] of iter) {
        if (loaded.size >= MAX_FILES) return;
        const rel = prefix ? `${prefix}/${entryName}` : entryName;
        if (handle.kind === "directory") {
          if (SKIP_DIRS.has(entryName)) continue;
          await walk(handle as FileSystemDirectoryHandle, rel);
        } else {
          const file = await (handle as FileSystemFileHandle).getFile();
          if (file.size > MAX_BYTES) continue;
          const text = await file.text();
          // Skip binary files containing null bytes
          if (text.includes("\0")) continue;
          loaded.set(rel, text);
        }
      }
    }

    await walk(rootHandle, "");
    return {
      supported: true,
      cancelled: false,
      name: `vfs://${rootHandle.name}`,
      files: loaded,
    };
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      return { supported: true, cancelled: true };
    }
    return {
      supported: true,
      cancelled: false,
      error: err instanceof Error ? err.message : "Failed to load local folder into VFS",
    };
  }
}
