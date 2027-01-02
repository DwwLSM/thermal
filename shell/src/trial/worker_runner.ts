import { normalizeVfsPath, VirtualWorkspace } from "./vfs";

export interface BrowserCommandResult {
  allowed: boolean;
  exit_code: number;
  timed_out: boolean;
  stdout: string;
  stderr: string;
  duration_ms: number;
  rejection_reason?: string;
}

const FORBIDDEN_META = /[;|&`><\r\n^]|\$\(|%[A-Za-z0-9_~:]+%/;

export function isBrowserCommandAllowed(command: string, allowlist: string[]): boolean {
  const trimmed = command.trim();
  if (!trimmed || FORBIDDEN_META.test(trimmed)) return false;
  return allowlist.some((raw) => {
    const entry = raw.trim();
    if (!entry) return false;
    return (
      trimmed === entry ||
      (trimmed.startsWith(entry) && /\s/.test(trimmed[entry.length] ?? ""))
    );
  });
}

// Worker bootstrap script: resolves relative JS modules from VFS snapshot,
// provides assert + console capture, and returns exact exit_code (0 or 1).
const WORKER_HARNESS_SOURCE = `
self.onmessage = function(ev) {
  const { entryPath, files, syntaxOnly, authorizedEnv } = ev.data;
  const stdout = [];
  const stderr = [];
  const processObj = { env: Object.assign({}, authorizedEnv || {}) };
  const fmt = (args) => args.map((a) => {
    if (typeof a === "string") return a;
    try { return JSON.stringify(a); } catch { return String(a); }
  }).join(" ");

  const customConsole = {
    log: (...a) => stdout.push(fmt(a)),
    info: (...a) => stdout.push(fmt(a)),
    warn: (...a) => stderr.push(fmt(a)),
    error: (...a) => stderr.push(fmt(a)),
  };

  function assertFn(cond, msg) {
    if (!cond) throw new Error(msg || "Assertion failed");
  }
  assertFn.ok = assertFn;
  assertFn.strictEqual = function(actual, expected, msg) {
    if (!Object.is(actual, expected)) {
      throw new Error((msg ? msg + ": " : "") + "Expected " + JSON.stringify(expected) + ", got " + JSON.stringify(actual));
    }
  };
  assertFn.equal = function(actual, expected, msg) {
    if (actual != expected) {
      throw new Error((msg ? msg + ": " : "") + "Expected " + JSON.stringify(expected) + ", got " + JSON.stringify(actual));
    }
  };
  assertFn.deepStrictEqual = function(actual, expected, msg) {
    if (JSON.stringify(actual) !== JSON.stringify(expected)) {
      throw new Error((msg ? msg + ": " : "") + "Expected " + JSON.stringify(expected) + ", got " + JSON.stringify(actual));
    }
  };

  function resolveModulePath(fromPath, spec) {
    if (spec === "assert" || spec === "node:assert") return "__builtin_assert__";
    const baseParts = fromPath.split("/").slice(0, -1);
    const specParts = spec.replace(/\\\\/g, "/").split("/");
    const out = spec.startsWith(".") ? [...baseParts] : [];
    for (const p of specParts) {
      if (!p || p === ".") continue;
      if (p === "..") out.pop();
      else out.push(p);
    }
    const candidate = out.join("/");
    if (Object.prototype.hasOwnProperty.call(files, candidate)) return candidate;
    if (Object.prototype.hasOwnProperty.call(files, candidate + ".js")) return candidate + ".js";
    if (Object.prototype.hasOwnProperty.call(files, candidate + ".mjs")) return candidate + ".mjs";
    throw new Error("Cannot resolve module '" + spec + "' from '" + fromPath + "'");
  }

  function transpileEsmToCjs(src) {
    let code = src;
    // import { a, b as c } from "./x.js"
    code = code.replace(
      /^\\s*import\\s+\\{([^}]+)\\}\\s+from\\s+["']([^"']+)["']\\s*;?/gm,
      (_, names, spec) => {
        const mapped = names
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
          .map((s) => s.replace(/\\s+as\\s+/g, ": "))
          .join(", ");
        return "const { " + mapped + " } = require(" + JSON.stringify(spec) + ");";
      }
    );
    // import def from "./x.js"
    code = code.replace(
      /^\\s*import\\s+([A-Za-z_$][\\w$]*)\\s+from\\s+["']([^"']+)["']\\s*;?/gm,
      (_, name, spec) =>
        "const __imp_" + name + " = require(" + JSON.stringify(spec) + "); const " + name + " = __imp_" + name + ".default ?? __imp_" + name + ";"
    );
    // export default ...
    code = code.replace(/^\\s*export\\s+default\\s+/gm, "exports.default = ");
    // export async function name(...) / export function name(...)
    code = code.replace(
      /^\\s*export\\s+(async\\s+)?function\\s+([A-Za-z_$][\\w$]*)/gm,
      (_, asyncKw, name) => (asyncKw || "") + "function " + name + "/*__EXPORT__*/"
    );
    const exportedFuncs = [];
    code = code.replace(/function\\s+([A-Za-z_$][\\w$]*)\\/\\*__EXPORT__\\*\\//g, (_, name) => {
      exportedFuncs.push(name);
      return "function " + name;
    });
    // export const/let/var name = ...
    code = code.replace(
      /^\\s*export\\s+(const|let|var)\\s+([A-Za-z_$][\\w$]*)/gm,
      (_, kw, name) => {
        exportedFuncs.push(name);
        return kw + " " + name;
      }
    );
    if (exportedFuncs.length > 0) {
      code += "\\n" + exportedFuncs.map((n) => "exports." + n + " = " + n + ";").join("\\n");
    }
    return code;
  }

  const cache = {};
  function runModule(modPath) {
    if (modPath === "__builtin_assert__") return assertFn;
    if (cache[modPath]) return cache[modPath].exports;
    if (!Object.prototype.hasOwnProperty.call(files, modPath)) {
      throw new Error("File not found in VFS: " + modPath);
    }
    const mod = { exports: {} };
    cache[modPath] = mod;
    const transformed = transpileEsmToCjs(files[modPath]);
    const localRequire = (spec) => runModule(resolveModulePath(modPath, spec));
    const fn = new Function("require", "module", "exports", "console", "assert", "process", transformed);
    fn(localRequire, mod, mod.exports, customConsole, assertFn, processObj);
    return mod.exports;
  }

  try {
    if (syntaxOnly) {
      let checked = 0;
      for (const p of Object.keys(files)) {
        if (p.endsWith(".js") || p.endsWith(".mjs")) {
          const transformed = transpileEsmToCjs(files[p]);
          new Function("require", "module", "exports", "console", "assert", transformed);
          checked += 1;
        }
      }
      stdout.push("Syntax check OK (" + checked + " JS files)");
      self.postMessage({ exit_code: 0, stdout: stdout.join("\\n"), stderr: stderr.join("\\n") });
      return;
    }
    runModule(entryPath);
    self.postMessage({ exit_code: 0, stdout: stdout.join("\\n"), stderr: stderr.join("\\n") });
  } catch (err) {
    stderr.push(err && err.stack ? String(err.stack) : String(err));
    self.postMessage({ exit_code: 1, stdout: stdout.join("\\n"), stderr: stderr.join("\\n") });
  }
};
`;

async function runJsInWorker(
  entryPath: string,
  files: Map<string, string>,
  timeoutMs: number,
  syntaxOnly = false,
  authorizedEnv: Record<string, string> = {}
): Promise<{ exit_code: number; timed_out: boolean; stdout: string; stderr: string }> {
  const blob = new Blob([WORKER_HARNESS_SOURCE], { type: "application/javascript" });
  const url = URL.createObjectURL(blob);
  const worker = new Worker(url);

  const fileObj: Record<string, string> = {};
  for (const [k, v] of files.entries()) {
    fileObj[k] = v;
  }

  return new Promise((resolve) => {
    let settled = false;
    const finish = (res: {
      exit_code: number;
      timed_out: boolean;
      stdout: string;
      stderr: string;
    }) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      worker.terminate();
      URL.revokeObjectURL(url);
      resolve(res);
    };

    const timer = window.setTimeout(() => {
      finish({
        exit_code: 124,
        timed_out: true,
        stdout: "",
        stderr: `Command timed out after ${timeoutMs}ms inside browser Web Worker`,
      });
    }, timeoutMs);

    worker.onmessage = (ev: MessageEvent<{ exit_code: number; stdout: string; stderr: string }>) => {
      finish({
        exit_code: ev.data.exit_code,
        timed_out: false,
        stdout: ev.data.stdout ?? "",
        stderr: ev.data.stderr ?? "",
      });
    };

    worker.onerror = (ev) => {
      finish({
        exit_code: 1,
        timed_out: false,
        stdout: "",
        stderr: ev.message || "Worker execution error",
      });
    };

    worker.postMessage({ entryPath, files: fileObj, syntaxOnly, authorizedEnv });
  });
}

export async function runBrowserCommand(
  command: string,
  allowlist: string[],
  vfs: VirtualWorkspace,
  timeoutMs = 4000,
  maxOutputBytes = 8192,
  authorizedEnv: Record<string, string> = {}
): Promise<BrowserCommandResult> {
  const started = performance.now();
  const trimmed = command.trim();

  if (!isBrowserCommandAllowed(trimmed, allowlist)) {
    return {
      allowed: false,
      exit_code: -1,
      timed_out: false,
      stdout: "",
      stderr: "",
      duration_ms: Math.round(performance.now() - started),
      rejection_reason: `Command rejected by allowlist policy: ${trimmed}`,
    };
  }

  const cap = (s: string) =>
    s.length > maxOutputBytes ? `${s.slice(0, maxOutputBytes)}\n...[truncated]` : s;

  const parts = trimmed.split(/\s+/);
  const bin = parts[0];

  if (bin === "git") {
    const sub = parts[1] ?? "";
    if (sub === "status") {
      const modified = vfs.entries().filter((e) => e.modified).map((e) => ` M ${e.path}`);
      return {
        allowed: true,
        exit_code: 0,
        timed_out: false,
        stdout: modified.length > 0 ? modified.join("\n") : "nothing to commit, working tree clean",
        stderr: "",
        duration_ms: Math.round(performance.now() - started),
      };
    }
    if (sub === "diff") {
      return {
        allowed: true,
        exit_code: 0,
        timed_out: false,
        stdout: cap(vfs.unifiedDiff()),
        stderr: "",
        duration_ms: Math.round(performance.now() - started),
      };
    }
    return {
      allowed: true,
      exit_code: 0,
      timed_out: false,
      stdout: "git (in-browser VFS emulation — install local Thermal binary for full native Git)",
      stderr: "",
      duration_ms: Math.round(performance.now() - started),
    };
  }

  if (bin === "ls") {
    const list = vfs.entries().map((e) => `${e.path} (${e.bytes} B)`).join("\n");
    return {
      allowed: true,
      exit_code: 0,
      timed_out: false,
      stdout: cap(list),
      stderr: "",
      duration_ms: Math.round(performance.now() - started),
    };
  }

  if (bin === "check") {
    const res = await runJsInWorker("", vfs.snapshotAll(), timeoutMs, true);
    const htmlIssues: string[] = [];
    let htmlChecked = 0;
    for (const entry of vfs.entries()) {
      if (entry.path.endsWith(".html") || entry.path.endsWith(".htm")) {
        htmlChecked += 1;
        const src = vfs.read(entry.path) ?? "";
        if (!src.trim()) htmlIssues.push(`${entry.path}: empty HTML file`);
      }
    }
    const extraOut = htmlChecked > 0 ? `\nHTML check OK (${htmlChecked} HTML files)` : "";
    return {
      allowed: true,
      exit_code: htmlIssues.length > 0 ? 1 : res.exit_code,
      timed_out: res.timed_out,
      stdout: cap((res.stdout + extraOut).trim()),
      stderr: cap([res.stderr, ...htmlIssues].filter(Boolean).join("\n")),
      duration_ms: Math.round(performance.now() - started),
    };
  }

  // node <script.js> | npm test | test
  let entry: string | null = null;
  if (bin === "node" && parts[1]) {
    entry = normalizeVfsPath(parts[1]);
  } else if (trimmed === "npm test" || bin === "test") {
    const candidate = vfs.entries().find((e) => e.path.startsWith("tests/") && e.path.endsWith(".js"));
    entry = candidate ? candidate.path : "tests/test_math.js";
  }

  if (!entry) {
    return {
      allowed: true,
      exit_code: 2,
      timed_out: false,
      stdout: "",
      stderr: `Browser runner supports JS execution (node <file.js>, npm test, check, ls, git status/diff). Full native shell execution is available in the local Thermal binary.`,
      duration_ms: Math.round(performance.now() - started),
    };
  }

  const res = await runJsInWorker(entry, vfs.snapshotAll(), timeoutMs, false, authorizedEnv);
  return {
    allowed: true,
    exit_code: res.exit_code,
    timed_out: res.timed_out,
    stdout: cap(res.stdout),
    stderr: cap(res.stderr),
    duration_ms: Math.round(performance.now() - started),
  };
}
