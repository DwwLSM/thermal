import { escapeHtml } from "./markdown";

export interface DiffStats {
  added: number;
  removed: number;
}

export function countDiffStats(diffText: string): DiffStats {
  let added = 0;
  let removed = 0;
  for (const line of diffText.split("\n")) {
    if (line.startsWith("+++") || line.startsWith("---")) continue;
    if (line.startsWith("+")) added += 1;
    else if (line.startsWith("-")) removed += 1;
  }
  return { added, removed };
}

export function renderUnifiedDiff(diffText: string): string {
  if (!diffText.trim()) {
    return `<div class="diff-empty">No diff changes.</div>`;
  }

  const lines = diffText.replace(/\r\n/g, "\n").split("\n");
  let oldLn = 0;
  let newLn = 0;
  const rows: string[] = [];

  for (const raw of lines) {
    if (raw.startsWith("diff --git") || raw.startsWith("index ")) {
      rows.push(
        `<div class="diff-row diff-file-hdr"><span class="diff-ln"></span><span class="diff-ln"></span><span class="diff-sig"></span><span class="diff-code">${escapeHtml(raw)}</span></div>`
      );
      continue;
    }
    if (raw.startsWith("--- ") || raw.startsWith("+++ ")) {
      rows.push(
        `<div class="diff-row diff-meta"><span class="diff-ln"></span><span class="diff-ln"></span><span class="diff-sig"></span><span class="diff-code">${escapeHtml(raw)}</span></div>`
      );
      continue;
    }
    const hunkMatch = raw.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$/);
    if (hunkMatch) {
      oldLn = Number(hunkMatch[1] ?? "1");
      newLn = Number(hunkMatch[2] ?? "1");
      rows.push(
        `<div class="diff-row diff-hunk"><span class="diff-ln">…</span><span class="diff-ln">…</span><span class="diff-sig"></span><span class="diff-code">${escapeHtml(raw)}</span></div>`
      );
      continue;
    }
    if (raw.startsWith("+")) {
      const lnStr = newLn > 0 ? String(newLn++) : "";
      rows.push(
        `<div class="diff-row diff-add"><span class="diff-ln"></span><span class="diff-ln">${lnStr}</span><span class="diff-sig">+</span><span class="diff-code">${escapeHtml(raw.slice(1))}</span></div>`
      );
    } else if (raw.startsWith("-")) {
      const lnStr = oldLn > 0 ? String(oldLn++) : "";
      rows.push(
        `<div class="diff-row diff-del"><span class="diff-ln">${lnStr}</span><span class="diff-ln"></span><span class="diff-sig">-</span><span class="diff-code">${escapeHtml(raw.slice(1))}</span></div>`
      );
    } else if (raw.startsWith(" ") || raw.length > 0) {
      const o = oldLn > 0 ? String(oldLn++) : "";
      const n = newLn > 0 ? String(newLn++) : "";
      const text = raw.startsWith(" ") ? raw.slice(1) : raw;
      rows.push(
        `<div class="diff-row diff-ctx"><span class="diff-ln">${o}</span><span class="diff-ln">${n}</span><span class="diff-sig"> </span><span class="diff-code">${escapeHtml(text)}</span></div>`
      );
    }
  }

  return `<div class="diff-view">${rows.join("")}</div>`;
}
