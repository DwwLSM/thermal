export interface DetectedSecret {
  value: string;
  suggestedName: string;
  maskedPreview: string;
  start: number;
  end: number;
}

export interface SecretSlotHint {
  name: string;
  label: string;
  placeholder: string;
}

export const COMMON_SECRET_SLOTS: SecretSlotHint[] = [
  { name: "HF_TOKEN", label: "Hugging Face", placeholder: "hf_..." },
  { name: "GITHUB_TOKEN", label: "GitHub PAT", placeholder: "ghp_... or github_pat_..." },
  { name: "OPENAI_API_KEY", label: "OpenAI", placeholder: "sk-..." },
  { name: "DEEPSEEK_API_KEY", label: "DeepSeek", placeholder: "sk-..." },
  { name: "OPENROUTER_API_KEY", label: "OpenRouter", placeholder: "sk-or-v1-..." },
  { name: "ANTHROPIC_API_KEY", label: "Anthropic", placeholder: "sk-ant-..." },
];

export function maskSecretPreview(secret: string): string {
  const s = secret.trim();
  if (!s) return "";
  if (s.length <= 7) return "••••";
  return `${s.slice(0, 3)}••••${s.slice(-3)}`;
}

const SECRET_PATTERNS: Array<{ name: string; regex: RegExp }> = [
  { name: "HF_TOKEN", regex: /\bhf_[A-Za-z0-9]{16,}\b/ },
  { name: "GITHUB_TOKEN", regex: /\bgithub_pat_[A-Za-z0-9_]{20,}\b/ },
  { name: "GITHUB_TOKEN", regex: /\bgh[pousr]_[A-Za-z0-9]{20,}\b/ },
  { name: "OPENROUTER_API_KEY", regex: /\bsk-or-v1-[A-Za-z0-9]{20,}\b/ },
  { name: "ANTHROPIC_API_KEY", regex: /\bsk-ant-[A-Za-z0-9_-]{20,}\b/ },
  { name: "OPENAI_API_KEY", regex: /\bsk-proj-[A-Za-z0-9_-]{20,}\b/ },
  { name: "OPENAI_API_KEY", regex: /\bsk-[A-Za-z0-9]{20,}\b/ },
  { name: "GEMINI_API_KEY", regex: /\bAIza[0-9A-Za-z_-]{30,}\b/ },
  { name: "AWS_ACCESS_KEY_ID", regex: /\bAKIA[0-9A-Z]{16}\b/ },
  { name: "SLACK_TOKEN", regex: /\bxox[baprs]-[A-Za-z0-9-]{16,}\b/ },
];

export function detectSecretInText(text: string): DetectedSecret | null {
  if (!text || text.length < 16) return null;
  for (const pat of SECRET_PATTERNS) {
    const m = pat.regex.exec(text);
    if (m && m[0]) {
      return {
        value: m[0],
        suggestedName: pat.name,
        maskedPreview: maskSecretPreview(m[0]),
        start: m.index,
        end: m.index + m[0].length,
      };
    }
  }
  return null;
}

export function normalizeSecretName(raw: string): string | null {
  const cleaned = raw.trim().replace(/-/g, "_").toUpperCase();
  if (!/^[A-Z_][A-Z0-9_]{1,63}$/.test(cleaned)) return null;
  return cleaned;
}
