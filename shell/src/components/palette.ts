import { escapeHtml } from "../markdown";

export interface PaletteCommand {
  id: string;
  title: string;
  shortcut?: string;
  run: () => void | Promise<void>;
}

export function renderCommandPalette(params: {
  open: boolean;
  query: string;
  commands: PaletteCommand[];
  selectedIndex: number;
}): string {
  if (!params.open) return "";
  const q = params.query.trim().toLowerCase();
  const filtered = q
    ? params.commands.filter((c) => c.title.toLowerCase().includes(q))
    : params.commands;

  const listHtml = filtered.length
    ? filtered
        .map(
          (c, idx) =>
            `<button type="button" class="palette-item ${idx === params.selectedIndex ? "active" : ""}" data-palette-id="${escapeHtml(c.id)}">` +
            `<span>${escapeHtml(c.title)}</span>` +
            `${c.shortcut ? `<span class="kbd">${escapeHtml(c.shortcut)}</span>` : ""}` +
            `</button>`
        )
        .join("")
    : `<div style="padding:14px;color:var(--text-muted);font-size:12.5px">No matching commands.</div>`;

  return `
    <div class="modal-backdrop" id="palette-backdrop">
      <div class="palette-modal" role="dialog" aria-modal="true" aria-label="Command Palette">
        <input
          class="palette-input"
          id="palette-input"
          type="text"
          value="${escapeHtml(params.query)}"
          placeholder="Type a command…"
          autocomplete="off"
        />
        <div class="palette-list">${listHtml}</div>
      </div>
    </div>
  `;
}
