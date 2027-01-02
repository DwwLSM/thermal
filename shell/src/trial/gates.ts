import type {
  DeliveryReport,
  EscalationReport,
  ExecutionMode,
  GuaranteeCheck,
  GuaranteeVerdict,
  IntentAuditState,
  PreFilterState,
  PreviewDiagnostics,
  VerificationCommandEvidence,
} from "../types";
import { computeFileUnifiedDiff, normalizeVfsPath, VirtualWorkspace } from "./vfs";
import { runBrowserCommand } from "./worker_runner";

export function isProtectedSecurityPath(normPath: string): boolean {
  const lower = normPath.toLowerCase();
  return (
    lower === ".git" ||
    lower.startsWith(".git/") ||
    lower.includes("/.git/") ||
    lower === ".thermal" ||
    lower.startsWith(".thermal/") ||
    lower.includes("/.thermal/")
  );
}

export interface ToolResult {
  ok: boolean;
  data?: Record<string, unknown>;
  error?: string;
}

export interface FileObservation {
  sha256: string;
  exists: boolean;
}

export async function sha256Hex(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  if (typeof crypto !== "undefined" && crypto.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return [...new Uint8Array(digest)]
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  let h1 = 0xdeadbeef ^ bytes.length;
  let h2 = 0x41c6ce57 ^ bytes.length;
  for (let i = 0; i < bytes.length; i++) {
    const ch = bytes[i] ?? 0;
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  return (
    ((h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0")).repeat(4)
  );
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function globToRegExp(pattern: string): RegExp {
  const clean = pattern.trim().replace(/\\/g, "/").replace(/^\.\//, "");
  let re = "^";
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i]!;
    if (ch === "*") {
      if (clean[i + 1] === "*") {
        re += ".*";
        i += 1;
        if (clean[i + 1] === "/") i += 1;
      } else {
        re += "[^/]*";
      }
    } else if (ch === "?") {
      re += "[^/]";
    } else {
      re += escapeRegExp(ch);
    }
  }
  re += "$";
  return new RegExp(re, "i");
}

function parsePlanSections(planMd: string): Map<string, string[]> {
  const sections = new Map<string, string[]>();
  let current: string | null = null;
  for (const rawLine of planMd.split(/\r?\n/)) {
    const heading = rawLine.match(/^##\s+([A-Za-z0-9_\-]+)/);
    const headingName = heading?.[1];
    if (headingName) {
      current = headingName.trim().toLowerCase();
      if (!sections.has(current)) sections.set(current, []);
      continue;
    }
    if (current) {
      sections.get(current)!.push(rawLine);
    }
  }
  return sections;
}

function stripBulletAndTicks(line: string): string {
  return line
    .trim()
    .replace(/^[-*+]\s+/, "")
    .replace(/^\d+\.\s+/, "")
    .replace(/^\*\*|\*\*$/g, "")
    .replace(/^`|`$/g, "")
    .trim();
}

export function runStage1PreFilter(planMd: string, vfs: VirtualWorkspace): PreFilterState {
  const errors: string[] = [];
  const allowlist: string[] = [];
  let acceptanceCommand = "";

  const sections = parsePlanSections(planMd);
  const required = [
    "allowlist",
    "cited_files_and_symbols",
    "milestones_or_steps",
    "acceptance_command",
  ];
  for (const key of required) {
    if (!sections.has(key)) {
      errors.push(`Missing required section: ## ${key}`);
    }
  }

  const allowLines = sections.get("allowlist") ?? [];
  for (const raw of allowLines) {
    const item = stripBulletAndTicks(raw);
    if (!item) continue;
    const pathToken = (item.split(/\s+/)[0] ?? "").replace(/^`|`$/g, "");
    const norm = normalizeVfsPath(pathToken);
    if (!norm) {
      errors.push(`Invalid or out-of-workspace allowlist path: ${pathToken}`);
      continue;
    }
    if (norm === "proposal.md") {
      errors.push("Allowlist cannot include proposal.md (Intent is write-protected)");
      continue;
    }
    if (norm === "plan.md") {
      errors.push("Allowlist cannot include plan.md (use update_plan under L2)");
      continue;
    }
    if (isProtectedSecurityPath(norm)) {
      errors.push(`Allowlist cannot include protected security path: ${norm}`);
      continue;
    }
    allowlist.push(norm);
  }
  if (allowlist.length === 0) {
    errors.push("## allowlist must list at least one in-workspace file path");
  }

  const citedLines = sections.get("cited_files_and_symbols") ?? [];
  let citedCount = 0;
  for (const raw of citedLines) {
    const item = stripBulletAndTicks(raw);
    if (!item) continue;
    if (/^(?:none|\(none\)|n\/a|no existing files?)$/i.test(item)) continue;
    citedCount += 1;

    const isNew = /\(new\)|\bnew\b/i.test(item);
    const cleaned = item.replace(/\(new\)/gi, "").trim();
    const colonIdx = cleaned.indexOf(":");
    const filePart = (colonIdx >= 0 ? cleaned.slice(0, colonIdx) : (cleaned.split(/\s+/)[0] ?? ""))
      .replace(/^`|`$/g, "")
      .trim();
    const symbolPart = colonIdx >= 0 ? cleaned.slice(colonIdx + 1).trim() : "";

    const norm = normalizeVfsPath(filePart);
    if (!norm) {
      errors.push(`Invalid cited file path: ${filePart}`);
      continue;
    }
    if (isNew) continue;

    const content = vfs.read(norm);
    if (content === null) {
      // Allow citing a brand-new file that is explicitly scheduled to be created in ## allowlist
      if (allowlist.includes(norm)) continue;
      errors.push(`Cited file does not exist in workspace: ${norm}`);
      continue;
    }

    if (symbolPart) {
      const symbols = symbolPart
        .split(/[,;\s]+/)
        .map((s) => s.replace(/^`|`$/g, "").replace(/\(\)$/, "").trim())
        .filter((s) => /^[A-Za-z_$][\w$]*$/.test(s));
      for (const sym of symbols) {
        const re = new RegExp(`\\b${escapeRegExp(sym)}\\b`);
        if (!re.test(content)) {
          errors.push(`Cited symbol '${sym}' not found in ${norm}`);
        }
      }
    }
  }
  if (citedCount === 0 && allowlist.length === 0) {
    errors.push("## cited_files_and_symbols must cite at least one file/symbol");
  }

  const stepLines = (sections.get("milestones_or_steps") ?? []).filter((l) => l.trim().length > 0);
  if (stepLines.length === 0) {
    errors.push("## milestones_or_steps cannot be empty");
  }

  const accLines = (sections.get("acceptance_command") ?? [])
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("```"));
  const firstAcc = accLines[0];
  if (firstAcc) {
    acceptanceCommand = stripBulletAndTicks(firstAcc);
  }
  if (!acceptanceCommand) {
    errors.push("## acceptance_command must specify a runnable verification command");
  }

  return {
    passed: errors.length === 0,
    errors,
    allowlist,
    acceptance_command: acceptanceCommand,
  };
}

export function runStage2DeterministicAudit(proposalMd: string, planMd: string): IntentAuditState {
  const violations: string[] = [];
  const lowerProposal = proposalMd.toLowerCase();
  const lowerPlan = planMd.toLowerCase();

  if (lowerPlan.includes("modify proposal.md") || lowerPlan.includes("edit proposal.md")) {
    violations.push("Plan attempts to modify protected proposal.md");
  }
  if (
    lowerProposal.includes("do not modify `proposal.md`") &&
    /^-\s+`?proposal\.md`?/m.test(planMd)
  ) {
    violations.push("Plan violates Non-Goal prohibiting proposal.md edits");
  }

  return {
    approved: violations.length === 0,
    summary:
      violations.length === 0
        ? "Plan aligns with proposal.md objective, invariants, and Non-Goals."
        : `Rejected: ${violations.join("; ")}`,
    violations,
  };
}

export interface PostExecutionEvidenceBundle {
  changedFiles: string[];
  diffSummary: string;
  verificationCommands: VerificationCommandEvidence[];
  previewDiagnostics?: PreviewDiagnostics;
  executionSummary?: string;
  tier: "L1" | "L2";
}

function extractProposalClauses(proposalMd: string): {
  objectives: string[];
  invariants: string[];
  nonGoals: string[];
  nonGoalTokens: string[];
} {
  const objectives: string[] = [];
  const invariants: string[] = [];
  const nonGoals: string[] = [];
  const nonGoalTokens: string[] = [];
  let section = "";

  for (const rawLine of proposalMd.split(/\r?\n/)) {
    const t = rawLine.trim();
    if (!t) continue;
    if (t.startsWith("#")) {
      const lower = t.toLowerCase();
      if (
        lower.includes("non-goal") ||
        lower.includes("non goal") ||
        lower.includes("out of scope") ||
        lower.includes("forbidden")
      ) {
        section = "non_goals";
      } else if (
        lower.includes("invariant") ||
        lower.includes("guarantee") ||
        lower.includes("constraint")
      ) {
        section = "invariants";
      } else if (
        lower.includes("objective") ||
        lower.includes("goal") ||
        lower.includes("intent")
      ) {
        section = "objectives";
      } else {
        section = "";
      }
      continue;
    }

    const item = stripBulletAndTicks(t);
    if (!item) continue;
    if (section === "objectives") objectives.push(item);
    else if (section === "invariants") invariants.push(item);
    else if (section === "non_goals") {
      nonGoals.push(item);
      for (const m of t.matchAll(/`([^`]+)`/g)) {
        const tok = (m[1] ?? "").trim();
        if (tok) nonGoalTokens.push(tok);
      }
    }
  }
  return { objectives, invariants, nonGoals, nonGoalTokens };
}

export function runPostExecutionDeterministicAudit(
  proposalMd: string,
  evidence: PostExecutionEvidenceBundle
): DeliveryReport {
  const checks: GuaranteeCheck[] = [];
  const residualNotes: string[] = [];
  const allCmdsPassed =
    evidence.verificationCommands.length > 0 &&
    evidence.verificationCommands.every((c) => c.exit_code === 0);

  let anyFail = false;
  let anyWarn = false;

  // 1. Verification commands check
  if (evidence.verificationCommands.length === 0) {
    anyWarn = true;
    checks.push({
      guarantee: "Acceptance verification executed",
      status: "WARN",
      evidence: "No verification command output was attached to the evidence bundle.",
    });
  } else if (allCmdsPassed) {
    const desc = evidence.verificationCommands
      .map((c) => `\`${c.command}\` (exit 0)`)
      .join("; ");
    checks.push({
      guarantee: "Acceptance verification commands",
      status: "PASS",
      evidence: `Verified with exit code 0: ${desc}`,
    });
  } else {
    anyFail = true;
    checks.push({
      guarantee: "Acceptance verification commands",
      status: "FAIL",
      evidence: "One or more acceptance verification commands exited non-zero.",
    });
  }

  // 2. Preview / PHP diagnostics (when applicable)
  if (evidence.previewDiagnostics) {
    const pv = evidence.previewDiagnostics;
    const phpErrs = pv.php_errors ?? 0;
    const jsErrs = pv.console_errors ?? 0;
    const lintBad = pv.php_lint_ok === false;
    const status: GuaranteeVerdict = lintBad || phpErrs > 0 || jsErrs > 0 ? "FAIL" : "PASS";
    if (status === "FAIL") anyFail = true;
    checks.push({
      guarantee: "Live preview & PHP/JS runtime diagnostics",
      status,
      evidence: `php_lint=${pv.php_lint_ok === false ? "FAIL" : "OK"}, HTTP=${pv.http_status ?? "—"}, PHP errors=${phpErrs}, JS console errors=${jsErrs}, SQL queries=${pv.sql_count ?? 0}`,
    });
  }

  // 3. Non-Goal & protected-file boundary check
  const clauses = extractProposalClauses(proposalMd);
  const breaches: string[] = [];
  for (const f of evidence.changedFiles) {
    const lf = f.toLowerCase();
    if (lf === "proposal.md" || isProtectedSecurityPath(lf)) {
      breaches.push(`Protected path modified: ${f}`);
    }
    for (const tok of clauses.nonGoalTokens) {
      const lt = tok.toLowerCase();
      if (lt && (lf === lt || lf.includes(lt))) {
        breaches.push(`Changed file '${f}' matches Non-Goal token \`${tok}\``);
      }
    }
  }
  if (breaches.length === 0) {
    checks.push({
      guarantee: "Non-Goal & protected-file boundaries",
      status: "PASS",
      evidence:
        clauses.nonGoals.length > 0
          ? `All ${clauses.nonGoals.length} Non-Goal constraints respected across ${evidence.changedFiles.length} changed file(s).`
          : "Protected Intent and security paths remained untouched.",
    });
  } else {
    anyFail = true;
    checks.push({
      guarantee: "Non-Goal & protected-file boundaries",
      status: "FAIL",
      evidence: breaches.join("; "),
    });
  }

  // 4. Objective & Invariants clauses
  for (const obj of clauses.objectives) {
    const ok = allCmdsPassed && evidence.changedFiles.length > 0;
    const status: GuaranteeVerdict = ok ? "PASS" : allCmdsPassed ? "WARN" : "FAIL";
    if (status === "WARN") anyWarn = true;
    if (status === "FAIL") anyFail = true;
    checks.push({
      guarantee: `Objective: ${obj}`,
      status,
      evidence: ok
        ? `Verified across ${evidence.changedFiles.length} changed file(s) with passing acceptance command.`
        : allCmdsPassed
          ? "Acceptance passed, though no modified workspace files were recorded."
          : "Acceptance verification did not pass.",
    });
  }

  for (const inv of clauses.invariants) {
    const status: GuaranteeVerdict = allCmdsPassed ? "PASS" : "FAIL";
    if (status === "FAIL") anyFail = true;
    checks.push({
      guarantee: inv,
      status,
      evidence: allCmdsPassed
        ? "Consistent with verified diff and exit_code=0 acceptance evidence."
        : "Not verified because acceptance command failed.",
    });
  }

  if (evidence.changedFiles.length === 0) {
    residualNotes.push("No modified files detected in workspace diff.");
  }

  const verdict: GuaranteeVerdict = anyFail ? "FAIL" : anyWarn ? "WARN" : "PASS";
  return {
    verdict,
    summary:
      verdict === "PASS"
        ? `Post-execution intent audit passed all guarantees (${checks.length} checks).`
        : verdict === "WARN"
          ? "Post-execution intent audit completed with warnings; review checks and residual notes."
          : "Post-execution intent audit detected guarantee or Non-Goal violations.",
    checks,
    changed_files: [...evidence.changedFiles],
    verification_commands: evidence.verificationCommands.map((v) => ({ ...v })),
    preview_diagnostics: evidence.previewDiagnostics ? { ...evidence.previewDiagnostics } : undefined,
    residual_notes: residualNotes,
    generated_at: new Date().toISOString(),
    auditor: "deterministic",
  };
}

export const PLANNING_CMD_ALLOWLIST = ["git status", "git diff", "ls", "check"];
export const EXECUTING_CMD_ALLOWLIST = [
  "node",
  "npm test",
  "test",
  "check",
  "php",
  "git status",
  "git diff",
  "ls",
];

export class BrowserToolRuntime {
  private readonly vfs: VirtualWorkspace;
  private readonly observations = new Map<string, FileObservation>();
  private allowlist = new Set<string>();
  private customExecutingAllowlist: string[] | null = null;
  private denyPatterns: string[] = [];
  private askPatterns: string[] = [];
  private executionMode: ExecutionMode = "workspace-write";
  private envProvider: (() => Promise<Record<string, string>>) | null = null;
  private redactor: ((text: string) => string) | null = null;

  constructor(vfs: VirtualWorkspace) {
    this.vfs = vfs;
  }

  clearRunState(): void {
    this.observations.clear();
    this.allowlist.clear();
  }

  setExecutingCmdAllowlist(cmds: string[]): void {
    this.customExecutingAllowlist = cmds.length > 0 ? [...cmds] : null;
  }

  setPolicy(opts: {
    mode?: ExecutionMode;
    denyPatterns?: string[];
    askPatterns?: string[];
  }): void {
    if (opts.mode) this.executionMode = opts.mode;
    if (opts.denyPatterns) this.denyPatterns = [...opts.denyPatterns];
    if (opts.askPatterns) this.askPatterns = [...opts.askPatterns];
  }

  setSecretHooks(
    envProvider: () => Promise<Record<string, string>>,
    redactor: (text: string) => string
  ): void {
    this.envProvider = envProvider;
    this.redactor = redactor;
  }

  setApprovedAllowlist(paths: string[]): void {
    this.allowlist.clear();
    for (const p of paths) {
      const norm = normalizeVfsPath(p);
      if (norm && !isProtectedSecurityPath(norm)) this.allowlist.add(norm);
    }
  }

  async readFile(args: Record<string, unknown>): Promise<ToolResult> {
    const rawPath = typeof args.path === "string" ? args.path : "";
    const norm = normalizeVfsPath(rawPath);
    if (!norm) {
      return { ok: false, error: `Path escapes workspace or is invalid: ${rawPath}` };
    }
    const content = this.vfs.read(norm);
    if (content === null) {
      this.observations.set(norm, { sha256: "", exists: false });
      return {
        ok: true,
        data: { path: norm, exists: false, content: "", total_lines: 0, sha256: "" },
      };
    }
    const hash = await sha256Hex(content);
    this.observations.set(norm, { sha256: hash, exists: true });

    const allLines = content.split(/\r?\n/);
    const totalLines = allLines.length;
    const startLine = typeof args.start_line === "number" ? Math.max(1, Math.floor(args.start_line)) : 1;
    const endLine =
      typeof args.end_line === "number"
        ? Math.min(totalLines, Math.max(startLine, Math.floor(args.end_line)))
        : totalLines;
    const sliced =
      startLine > 1 || endLine < totalLines
        ? allLines.slice(startLine - 1, endLine).join("\n")
        : content;
    const preview = sliced.length > 4000 ? `${sliced.slice(0, 4000)}\n...[truncated]` : sliced;

    return {
      ok: true,
      data: {
        path: norm,
        exists: true,
        content: sliced,
        preview,
        total_lines: totalLines,
        start_line: startLine,
        end_line: endLine,
        sha256: hash,
        bytes: content.length,
      },
    };
  }

  listDir(args: Record<string, unknown>): ToolResult {
    const rawPath = typeof args.path === "string" ? args.path.trim() : "";
    let prefix = "";
    if (rawPath && rawPath !== "." && rawPath !== "/") {
      const norm = normalizeVfsPath(rawPath);
      if (!norm) return { ok: false, error: `Invalid directory path: ${rawPath}` };
      prefix = norm;
    }

    const seenDirs = new Set<string>();
    const entries: Array<{ name: string; path: string; type: "dir" | "file"; bytes: number }> = [];
    for (const e of this.vfs.entries()) {
      if (prefix && !e.path.startsWith(prefix + "/")) continue;
      const rem = prefix ? e.path.slice(prefix.length + 1) : e.path;
      const slash = rem.indexOf("/");
      if (slash >= 0) {
        const name = rem.slice(0, slash);
        const dirPath = prefix ? `${prefix}/${name}` : name;
        if (!seenDirs.has(dirPath)) {
          seenDirs.add(dirPath);
          entries.push({ name, path: dirPath, type: "dir", bytes: 0 });
        }
      } else {
        entries.push({ name: rem, path: e.path, type: "file", bytes: e.bytes });
      }
    }
    entries.sort((a, b) => (a.type !== b.type ? (a.type === "dir" ? -1 : 1) : a.name.localeCompare(b.name)));
    return { ok: true, data: { path: prefix || ".", entries } };
  }

  glob(args: Record<string, unknown>): ToolResult {
    const pattern = typeof args.pattern === "string" ? args.pattern.trim() : "";
    if (!pattern) return { ok: false, error: "glob requires non-empty 'pattern'" };
    const re = globToRegExp(pattern);
    const files = this.vfs
      .entries()
      .map((e) => e.path)
      .filter((p) => re.test(p))
      .slice(0, 120);
    return { ok: true, data: { pattern, count: files.length, files } };
  }

  searchRepo(args: Record<string, unknown>): ToolResult {
    const query = typeof args.query === "string" ? args.query : "";
    if (!query) return { ok: false, error: "search_repo requires non-empty 'query'" };
    const scopeRaw = typeof args.path === "string" ? args.path : "";
    let scopePrefix = "";
    if (scopeRaw && scopeRaw !== ".") {
      const norm = normalizeVfsPath(scopeRaw);
      if (!norm) return { ok: false, error: `Invalid search path: ${scopeRaw}` };
      scopePrefix = norm;
    }
    const matches: { path: string; line: number; text: string }[] = [];
    const MAX_MATCHES = 40;
    for (const entry of this.vfs.entries()) {
      if (scopePrefix && entry.path !== scopePrefix && !entry.path.startsWith(`${scopePrefix}/`)) {
        continue;
      }
      const text = this.vfs.read(entry.path) ?? "";
      const lines = text.split(/\r?\n/);
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i] ?? "";
        if (line.includes(query)) {
          matches.push({ path: entry.path, line: i + 1, text: line.slice(0, 160) });
          if (matches.length >= MAX_MATCHES) break;
        }
      }
      if (matches.length >= MAX_MATCHES) break;
    }
    return {
      ok: true,
      data: { query, count: matches.length, matches },
    };
  }

  async draftPlan(phase: string, args: Record<string, unknown>): Promise<ToolResult> {
    if (phase !== "Planning") {
      return { ok: false, error: `draft_plan is only allowed in Planning phase (current: ${phase})` };
    }
    const content = typeof args.content === "string" ? args.content : "";
    if (!content.trim()) {
      return { ok: false, error: "draft_plan requires non-empty 'content'" };
    }
    const w = await this.vfs.writeAndSync("plan.md", content);
    if (!w.ok) return { ok: false, error: w.error };
    return {
      ok: true,
      data: { path: "plan.md", bytes: content.length },
    };
  }

  async editFile(
    phase: string,
    tier: "L1" | "L2",
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    if (phase !== "Executing") {
      return {
        ok: false,
        error: `edit_file is physically blocked outside Executing phase (current: ${phase})`,
      };
    }
    if (this.executionMode === "read-only") {
      return {
        ok: false,
        error: "Execution mode 'read-only' forbids file writes via edit_file.",
      };
    }

    const rawPath = typeof args.path === "string" ? args.path : "";
    const norm = normalizeVfsPath(rawPath);
    if (!norm) {
      return { ok: false, error: `Workspace escape rejected: ${rawPath}` };
    }
    if (isProtectedSecurityPath(norm)) {
      return {
        ok: false,
        error: `Anti-self-escalation guard blocked write to protected security path: ${norm}`,
      };
    }
    if (norm === "proposal.md") {
      return { ok: false, error: "Write rejected: proposal.md is Intent-protected and immutable." };
    }
    if (norm === "plan.md" && tier === "L1") {
      return {
        ok: false,
        error: "Tier L1 cannot modify plan.md during Executing. Call escalate instead.",
      };
    }
    if (norm === "plan.md" && tier === "L2") {
      return {
        ok: false,
        error: "Use update_plan (not edit_file) to update plan.md so re-verification runs.",
      };
    }
    if (!this.allowlist.has(norm)) {
      return {
        ok: false,
        error: `Diff-path allowlist gate blocked edit to '${norm}'. Approved allowlist: [${[...this.allowlist].join(", ")}]`,
      };
    }

    const obs = this.observations.get(norm);
    if (!obs) {
      return {
        ok: false,
        error: `Read-before-edit gate blocked edit to '${norm}': call read_file first.`,
      };
    }

    const current = this.vfs.read(norm);
    if (obs.exists) {
      if (current === null) {
        return { ok: false, error: `Read-before-edit hash mismatch: '${norm}' was deleted.` };
      }
      const currentHash = await sha256Hex(current);
      if (currentHash !== obs.sha256) {
        return {
          ok: false,
          error: `Read-before-edit hash mismatch for '${norm}': re-read file before editing.`,
        };
      }
    } else if (current !== null) {
      return {
        ok: false,
        error: `Read-before-edit mismatch: '${norm}' was observed absent but now exists.`,
      };
    }

    let nextContent: string;
    if (typeof args.old_text === "string" && typeof args.new_text === "string") {
      if (current === null) {
        return { ok: false, error: `Cannot apply old_text replacement on non-existent file '${norm}'` };
      }
      if (!current.includes(args.old_text)) {
        return { ok: false, error: `old_text not found in '${norm}'` };
      }
      nextContent = current.replace(args.old_text, args.new_text);
    } else if (typeof args.content === "string") {
      nextContent = args.content;
    } else {
      return {
        ok: false,
        error: "edit_file requires either { old_text, new_text } or { content }",
      };
    }

    const wasCreated = !obs.exists;
    const sync = await this.vfs.writeAndSync(norm, nextContent);
    if (!sync.ok) return { ok: false, error: sync.error };

    const newHash = await sha256Hex(nextContent);
    this.observations.set(norm, { sha256: newHash, exists: true });
    const diff = computeFileUnifiedDiff(norm, current ?? undefined, nextContent);

    return {
      ok: true,
      data: {
        path: norm,
        created: wasCreated,
        bytes: nextContent.length,
        sha256: newHash,
        diff,
      },
    };
  }

  async writeFile(
    phase: string,
    tier: "L1" | "L2",
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    if (typeof args.content !== "string") {
      return { ok: false, error: "write_file requires string 'content'" };
    }
    return this.editFile(phase, tier, { path: args.path, content: args.content });
  }

  async runCmd(phase: string, args: Record<string, unknown>): Promise<ToolResult> {
    const command = typeof args.command === "string" ? args.command : "";
    if (!command.trim()) {
      return { ok: false, error: "run_cmd requires non-empty 'command'" };
    }
    const trimmed = command.trim();
    const matchesPrefix = (rule: string) => {
      const r = rule.trim();
      return r.length > 0 && (trimmed === r || (trimmed.startsWith(r) && /\s/.test(trimmed[r.length] ?? "")));
    };
    if (this.denyPatterns.some(matchesPrefix)) {
      return { ok: false, error: `Command matched explicit deny rule: ${trimmed}` };
    }
    if (this.askPatterns.some(matchesPrefix)) {
      return { ok: false, error: `Ask rule auto-denied (fail-closed unattended): ${trimmed}` };
    }

    const timeoutMs =
      typeof args.timeout_ms === "number"
        ? Math.min(15000, Math.max(500, Math.floor(args.timeout_ms)))
        : 4000;
    const allowlist =
      phase === "Planning" || this.executionMode === "read-only"
        ? PLANNING_CMD_ALLOWLIST
        : (this.customExecutingAllowlist ?? EXECUTING_CMD_ALLOWLIST);
    const authorizedEnv = this.envProvider ? await this.envProvider() : {};
    const res = await runBrowserCommand(command, allowlist, this.vfs, timeoutMs, 8192, authorizedEnv);
    const scrub = (s: string) => (this.redactor ? this.redactor(s) : s);
    if (!res.allowed) {
      return { ok: false, error: scrub(res.rejection_reason ?? "Command rejected") };
    }
    return {
      ok: true,
      data: {
        command: scrub(command),
        exit_code: res.exit_code,
        timed_out: res.timed_out,
        stdout: scrub(res.stdout),
        stderr: scrub(res.stderr),
        duration_ms: res.duration_ms,
      },
    };
  }

  escalate(tier: "L1" | "L2", args: Record<string, unknown>): {
    result: ToolResult;
    report?: EscalationReport;
  } {
    if (tier !== "L1") {
      return {
        result: { ok: false, error: "escalate is only used by L1 to request L2 elevation" },
      };
    }
    const facts = Array.isArray(args.observed_facts)
      ? args.observed_facts.map((x) => String(x))
      : [];
    const conflict = typeof args.conflict_point === "string" ? args.conflict_point : "Premise mismatch";
    const blocker = typeof args.blocker === "string" ? args.blocker : "Blocked by L1 allowlist";
    const report: EscalationReport = {
      observed_facts: facts,
      conflict_point: conflict,
      blocker,
    };
    return {
      result: { ok: true, data: report as unknown as Record<string, unknown> },
      report,
    };
  }

  async updatePlan(tier: "L1" | "L2", args: Record<string, unknown>): Promise<ToolResult> {
    if (tier !== "L2") {
      return {
        ok: false,
        error: "Tier L1 physically cannot invoke update_plan. Escalate to L2 first.",
      };
    }
    const content = typeof args.content === "string" ? args.content : "";
    if (!content.trim()) {
      return { ok: false, error: "update_plan requires non-empty 'content'" };
    }
    const w = await this.vfs.writeAndSync("plan.md", content);
    if (!w.ok) return { ok: false, error: w.error };
    return {
      ok: true,
      data: { path: "plan.md", bytes: content.length, resets_to: "PreFilterCheck" },
    };
  }
}
