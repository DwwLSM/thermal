// Lightweight, zero-dependency, XSS-safe Markdown + syntax highlighter for Thermal Shell.

export function escapeHtml(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const KEYWORDS: Record<string, Set<string>> = {
  ts: new Set([
    "import", "export", "from", "const", "let", "var", "function", "async", "await",
    "return", "if", "else", "for", "while", "switch", "case", "break", "continue",
    "class", "interface", "type", "extends", "implements", "new", "try", "catch",
    "finally", "throw", "typeof", "keyof", "readonly", "private", "public", "protected",
    "true", "false", "null", "undefined", "void", "as", "in", "of",
  ]),
  cpp: new Set([
    "include", "namespace", "class", "struct", "enum", "template", "typename", "concept",
    "requires", "constexpr", "const", "auto", "void", "int", "bool", "double", "float",
    "char", "size_t", "std", "return", "if", "else", "for", "while", "switch", "case",
    "break", "continue", "public", "private", "protected", "virtual", "override", "final",
    "noexcept", "nullptr", "true", "false", "using", "typedef", "static", "inline",
  ]),
  py: new Set([
    "def", "class", "import", "from", "as", "return", "if", "elif", "else", "for",
    "while", "in", "not", "and", "or", "is", "None", "True", "False", "try", "except",
    "finally", "with", "yield", "lambda", "pass", "break", "continue", "raise", "assert",
    "async", "await",
  ]),
  sh: new Set([
    "if", "then", "else", "fi", "for", "do", "done", "while", "case", "esac", "export",
    "local", "return", "echo", "cd", "git", "cmake", "ctest", "pnpm", "npm", "node", "python",
  ]),
};

function langGroup(lang: string): string {
  const l = lang.toLowerCase().trim();
  if (["ts", "tsx", "js", "jsx", "mjs", "cjs", "typescript", "javascript"].includes(l)) return "ts";
  if (["c", "cc", "cpp", "cxx", "h", "hpp", "c++"].includes(l)) return "cpp";
  if (["py", "python"].includes(l)) return "py";
  if (["sh", "bash", "zsh", "shell", "powershell", "ps1"].includes(l)) return "sh";
  if (l === "json") return "json";
  if (l === "diff" || l === "patch") return "diff";
  return "";
}

export function highlightCode(code: string, lang: string): string {
  const group = langGroup(lang);
  if (group === "diff") {
    return code
      .split("\n")
      .map((line) => {
        const esc = escapeHtml(line);
        if (line.startsWith("+++") || line.startsWith("---")) return `<span class="tok-meta">${esc}</span>`;
        if (line.startsWith("@@")) return `<span class="tok-hunk">${esc}</span>`;
        if (line.startsWith("+")) return `<span class="tok-add">${esc}</span>`;
        if (line.startsWith("-")) return `<span class="tok-del">${esc}</span>`;
        return esc;
      })
      .join("\n");
  }

  if (group === "json") {
    const escaped = escapeHtml(code);
    return escaped.replace(
      /(&quot;(?:\\.|[^&])*?&quot;)(\s*:)?|\b(true|false|null)\b|\b(-?\d+(?:\.\d+)?)\b/g,
      (m, str: string | undefined, colon: string | undefined, kw: string | undefined, num: string | undefined) => {
        if (str) {
          return colon
            ? `<span class="tok-prop">${str}</span>${colon}`
            : `<span class="tok-str">${str}</span>`;
        }
        if (kw) return `<span class="tok-kw">${kw}</span>`;
        if (num) return `<span class="tok-num">${num}</span>`;
        return m;
      }
    );
  }

  const kwSet = KEYWORDS[group];
  if (!kwSet) {
    return escapeHtml(code);
  }

  const lines = code.split("\n");
  return lines
    .map((line) => {
      // Single-line comment split
      let codePart = line;
      let commentPart = "";
      if (group === "py" || group === "sh") {
        const idx = findCommentStart(line, "#");
        if (idx >= 0) {
          codePart = line.slice(0, idx);
          commentPart = line.slice(idx);
        }
      } else {
        const idx = findCommentStart(line, "//");
        if (idx >= 0) {
          codePart = line.slice(0, idx);
          commentPart = line.slice(idx);
        }
      }

      const tokenized = escapeHtml(codePart).replace(
        /(&quot;(?:\\.|[^&])*?&quot;|&#39;(?:\\.|[^&])*?&#39;|`[^`]*`)|\b([A-Za-z_][A-Za-z0-9_]*)\b|\b(\d+(?:\.\d+)?)\b/g,
        (m, str: string | undefined, ident: string | undefined, num: string | undefined) => {
          if (str) return `<span class="tok-str">${str}</span>`;
          if (num) return `<span class="tok-num">${num}</span>`;
          if (ident && kwSet.has(ident)) return `<span class="tok-kw">${ident}</span>`;
          if (ident && /^[A-Z][A-Za-z0-9_]*$/.test(ident)) return `<span class="tok-type">${ident}</span>`;
          return m;
        }
      );

      if (commentPart) {
        return `${tokenized}<span class="tok-cmt">${escapeHtml(commentPart)}</span>`;
      }
      return tokenized;
    })
    .join("\n");
}

function findCommentStart(line: string, marker: string): number {
  let inSingle = false;
  let inDouble = false;
  let inBacktick = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    const prev = i > 0 ? line[i - 1] : "";
    if (c === "'" && !inDouble && !inBacktick && prev !== "\\") inSingle = !inSingle;
    else if (c === '"' && !inSingle && !inBacktick && prev !== "\\") inDouble = !inDouble;
    else if (c === "`" && !inSingle && !inDouble && prev !== "\\") inBacktick = !inBacktick;
    else if (!inSingle && !inDouble && !inBacktick && line.startsWith(marker, i)) {
      return i;
    }
  }
  return -1;
}

export function guessLanguageFromPath(path: string): string {
  const ext = path.split(".").pop()?.toLowerCase() ?? "";
  const map: Record<string, string> = {
    ts: "ts", tsx: "ts", js: "js", jsx: "js", mjs: "js", cjs: "js",
    cpp: "cpp", cc: "cpp", cxx: "cpp", hpp: "cpp", h: "cpp", c: "cpp",
    py: "py", json: "json", sh: "sh", bash: "sh", ps1: "sh",
    md: "md", css: "css", html: "html", yml: "yaml", yaml: "yaml",
    diff: "diff", patch: "diff",
  };
  return map[ext] ?? "";
}

function renderInline(raw: string): string {
  // Protect inline code spans first
  const spans: string[] = [];
  let text = raw.replace(/`([^`\n]+)`/g, (_m, code: string) => {
    const idx = spans.length;
    spans.push(`<code class="md-inline-code">${escapeHtml(code)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  text = escapeHtml(text);
  // Bold + italic
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  // Links [label](url) — allow http/https/relative only
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|\.\/[^\s)]+)\)/g, (_m, label: string, url: string) => {
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  // Restore inline code spans
  text = text.replace(/\u0000CODE(\d+)\u0000/g, (_m, idxStr: string) => spans[Number(idxStr)] ?? "");
  return text;
}

export function renderMarkdown(md: string): string {
  if (!md) return "";
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i] ?? "";

    // Fenced code block
    const fenceMatch = line.match(/^```([A-Za-z0-9_+-]*)\s*$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] ?? "";
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !(lines[i] ?? "").startsWith("```")) {
        codeLines.push(lines[i] ?? "");
        i++;
      }
      if (i < lines.length) i++;
      const rawCode = codeLines.join("\n");
      const highlighted = highlightCode(rawCode, lang);
      const label = lang || "text";
      out.push(
        `<div class="md-code-block">` +
          `<div class="md-code-head">` +
            `<span class="md-code-lang">${escapeHtml(label)}</span>` +
            `<button class="md-copy-btn" type="button" data-copy-code="${escapeHtml(rawCode)}">Copy</button>` +
          `</div>` +
          `<pre class="md-code-pre"><code>${highlighted}</code></pre>` +
        `</div>`
      );
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Headings
    const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const level = (hMatch[1] ?? "#").length;
      out.push(`<h${level} class="md-h${level}">${renderInline(hMatch[2] ?? "")}</h${level}>`);
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) {
      out.push(`<hr class="md-hr" />`);
      i++;
      continue;
    }

    // Blockquote
    if (line.startsWith("> ")) {
      const bqLines: string[] = [];
      while (i < lines.length && (lines[i] ?? "").startsWith("> ")) {
        bqLines.push((lines[i] ?? "").slice(2));
        i++;
      }
      out.push(`<blockquote class="md-quote">${bqLines.map(renderInline).join("<br/>")}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i] ?? "")) {
        items.push((lines[i] ?? "").replace(/^\s*[-*]\s+/, ""));
        i++;
      }
      out.push(`<ul class="md-ul">${items.map((it) => `<li>${renderInline(it)}</li>`).join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i] ?? "")) {
        items.push((lines[i] ?? "").replace(/^\s*\d+\.\s+/, ""));
        i++;
      }
      out.push(`<ol class="md-ol">${items.map((it) => `<li>${renderInline(it)}</li>`).join("")}</ol>`);
      continue;
    }

    // Paragraph (collect consecutive plain lines)
    const pLines: string[] = [];
    while (
      i < lines.length &&
      (lines[i] ?? "").trim() !== "" &&
      !(lines[i] ?? "").startsWith("```") &&
      !/^#{1,4}\s+/.test(lines[i] ?? "") &&
      !/^\s*[-*]\s+/.test(lines[i] ?? "") &&
      !/^\s*\d+\.\s+/.test(lines[i] ?? "") &&
      !(lines[i] ?? "").startsWith("> ")
    ) {
      pLines.push(lines[i] ?? "");
      i++;
    }
    out.push(`<p class="md-p">${pLines.map(renderInline).join("<br/>")}</p>`);
  }

  return out.join("");
}
