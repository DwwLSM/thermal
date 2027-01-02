// Official Qwen4-35B-A3B Chat Template Formatter & Streaming <think> / <tool_call> Parser
// Uses segment-based `allow_special` encoding so control tokens (<|im_start|>, <|im_end|>,
// <think>, </think>, <tool_call>, </tool_call>) are tokenized as special IDs while user/tool
// payloads use `allow_special = false` (preventing control-token injection from code snippets).

export const QWEN4_SPECIAL_IDS = {
  ENDOFTEXT: 248044,
  IM_START: 248045,
  IM_END: 248046,
  TOOL_CALL_OPEN: 248058,
  TOOL_CALL_CLOSE: 248059,
  THINK_OPEN: 248068,
  THINK_CLOSE: 248069,
};

export function buildQwen4ToolsInstruction(tools) {
  if (!Array.isArray(tools) || tools.length === 0) return '';
  const compact = tools.map((t) => {
    const fn = t && typeof t === 'object' && t.function ? t.function : t;
    return {
      type: 'function',
      function: {
        name: fn?.name || '',
        description: fn?.description || '',
        parameters: fn?.parameters || { type: 'object', properties: {} },
      },
    };
  });
  return [
    '# Tools',
    '',
    'You may call one or more functions to assist with the user query.',
    '',
    'You are provided with function signatures within <tools></tools> XML tags:',
    '<tools>',
    ...compact.map((c) => JSON.stringify(c)),
    '</tools>',
    '',
    'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:',
    '<tool_call>',
    '{"name": <function-name>, "arguments": <args-json-object>}',
    '</tool_call>',
  ].join('\n');
}

// Formats OpenAI-style messages into `{ text, allowSpecial }` segments for Qwen4-35B-A3B.
// Supports roles: system, developer (mapped to system), user, assistant (with reasoning_content
// & tool_calls), and tool (grouped into <tool_response> blocks inside a user turn).
export function formatQwen4ChatSegments(
  messages,
  {
    tools = null,
    addGenerationPrompt = true,
    reasoningEffort = 'medium', // 'none' | 'low' | 'medium' | 'high'
    preserveThinking = false,
  } = {}
) {
  const segs = [];
  const pushSpecial = (text) => {
    if (text) segs.push({ text, allowSpecial: true });
  };
  const pushData = (text) => {
    if (text) segs.push({ text, allowSpecial: false });
  };

  const toolInstr = buildQwen4ToolsInstruction(tools);
  const normMsgs = Array.isArray(messages) ? messages : [];

  // 1. Collect leading system/developer messages
  const sysParts = [];
  let startIdx = 0;
  while (
    startIdx < normMsgs.length &&
    (normMsgs[startIdx]?.role === 'system' || normMsgs[startIdx]?.role === 'developer')
  ) {
    const c = normMsgs[startIdx]?.content;
    if (typeof c === 'string' && c.length > 0) sysParts.push(c);
    startIdx++;
  }
  if (toolInstr) sysParts.push(toolInstr);

  if (sysParts.length > 0) {
    pushSpecial('<|im_start|>');
    pushData('system\n');
    pushData(sysParts.join('\n\n'));
    pushSpecial('<|im_end|>');
    pushData('\n');
  }

  // Find last user index so thinking is preserved only when requested or after the last user turn
  let lastUserIdx = -1;
  for (let i = startIdx; i < normMsgs.length; ++i) {
    if (normMsgs[i]?.role === 'user') lastUserIdx = i;
  }

  // 2. Emit conversation turns (coalescing consecutive `tool` turns per Qwen4 ChatML spec)
  for (let i = startIdx; i < normMsgs.length; ++i) {
    const m = normMsgs[i];
    if (!m) continue;
    const role = m.role === 'developer' ? 'system' : m.role;

    if (role === 'system') {
      pushSpecial('<|im_start|>');
      pushData('system\n');
      pushData(String(m.content ?? ''));
      pushSpecial('<|im_end|>');
      pushData('\n');
      continue;
    }

    if (role === 'user') {
      pushSpecial('<|im_start|>');
      pushData('user\n');
      pushData(String(m.content ?? ''));
      pushSpecial('<|im_end|>');
      pushData('\n');
      continue;
    }

    if (role === 'tool') {
      pushSpecial('<|im_start|>');
      pushData('user\n');
      let j = i;
      let first = true;
      while (j < normMsgs.length && normMsgs[j]?.role === 'tool') {
        if (!first) pushData('\n');
        first = false;
        pushData('<tool_response>\n');
        pushData(String(normMsgs[j]?.content ?? ''));
        pushData('\n</tool_response>');
        j++;
      }
      i = j - 1;
      pushSpecial('<|im_end|>');
      pushData('\n');
      continue;
    }

    if (role === 'assistant') {
      pushSpecial('<|im_start|>');
      pushData('assistant\n');
      const keepReasoning = Boolean(preserveThinking || i > lastUserIdx);
      const reasoning = typeof m.reasoning_content === 'string' ? m.reasoning_content.trim() : '';
      if (keepReasoning && reasoning) {
        pushSpecial('<think>');
        pushData('\n' + reasoning + '\n');
        pushSpecial('</think>');
        pushData('\n\n');
      }
      const content = typeof m.content === 'string' ? m.content : '';
      if (content) pushData(content);

      if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        let needNl = content.length > 0;
        for (const tc of m.tool_calls) {
          if (needNl) pushData('\n');
          needNl = true;
          const fnName = tc?.function?.name || tc?.name || '';
          let argsObj = tc?.function?.arguments ?? tc?.arguments ?? {};
          if (typeof argsObj === 'string') {
            try {
              argsObj = JSON.parse(argsObj);
            } catch {
              // Keep raw string if invalid JSON
            }
          }
          pushSpecial('<tool_call>');
          pushData('\n' + JSON.stringify({ name: fnName, arguments: argsObj }) + '\n');
          pushSpecial('</tool_call>');
        }
      }
      pushSpecial('<|im_end|>');
      pushData('\n');
    }
  }

  // 3. Assistant generation prefix
  if (addGenerationPrompt) {
    pushSpecial('<|im_start|>');
    pushData('assistant\n');
    if (reasoningEffort === 'none') {
      // Official Qwen3/Qwen4 no-think empty block
      pushSpecial('<think>');
      pushData('\n\n');
      pushSpecial('</think>');
      pushData('\n\n');
    } else if (reasoningEffort === 'low' || reasoningEffort === 'medium' || reasoningEffort === 'high') {
      pushSpecial('<think>');
      pushData('\n');
    }
  }

  return segs;
}

// Encodes segmented Qwen4 chat prompt directly into token IDs via the C++23 WASM Static BPE Tokenizer
export function encodeQwen4Chat(wasmMod, messages, options = {}) {
  const segs = formatQwen4ChatSegments(messages, options);
  const allIds = [];
  for (const seg of segs) {
    const byteLen = wasmMod.lengthBytesUTF8(seg.text);
    const ptr = wasmMod._malloc(Math.max(1, byteLen + 1));
    try {
      wasmMod.stringToUTF8(seg.text, ptr, byteLen + 1);
      const n = wasmMod._thermal_q4_tok_encode(ptr, byteLen, seg.allowSpecial ? 1 : 0);
      if (n > 0) {
        const idsPtr = wasmMod._thermal_q4_tok_ids_ptr();
        const view = new Uint32Array(wasmMod.HEAPU32.buffer, idsPtr, n);
        for (let i = 0; i < n; ++i) allIds.push(view[i]);
      }
    } finally {
      wasmMod._free(ptr);
    }
  }
  return new Uint32Array(allIds);
}

// Parses a single <tool_call> inner block (JSON or XML <function=...><parameter=...>...</function>)
export function parseSingleToolCallPayload(inner, callIdx = 1) {
  const trimmed = String(inner || '').trim();
  if (!trimmed) return null;

  // 1. Standard JSON form: {"name": "...", "arguments": {...}}
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed.name === 'string' && parsed.name.trim()) {
      const rawArgs = parsed.arguments ?? parsed.parameters ?? {};
      const argStr = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs);
      return {
        id: `call_q4_${Date.now()}_${callIdx}`,
        type: 'function',
        function: {
          name: parsed.name.trim(),
          arguments: argStr,
        },
      };
    }
  } catch {
    // Try XML fallback below
  }

  // 2. Qwen3.5/Qwen4 XML fallback: <function=read_file><parameter=path>src/a.js</parameter></function>
  const fnMatch = /<function=([^>\s]+)>([\s\S]*?)<\/function>/i.exec(trimmed);
  if (fnMatch) {
    const name = fnMatch[1].trim();
    const body = fnMatch[2];
    const args = {};
    const paramRe = /<parameter=([^>\s]+)>([\s\S]*?)<\/parameter>/gi;
    let pm;
    while ((pm = paramRe.exec(body)) !== null) {
      const k = pm[1].trim();
      const rawVal = pm[2].trim();
      try {
        args[k] = JSON.parse(rawVal);
      } catch {
        args[k] = rawVal;
      }
    }
    return {
      id: `call_q4_${Date.now()}_${callIdx}`,
      type: 'function',
      function: {
        name,
        arguments: JSON.stringify(args),
      },
    };
  }

  return null;
}

export function parseToolCallsFromText(raw) {
  const toolCalls = [];
  let idx = 0;

  let cleaned = String(raw || '').replace(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi, (full, inner) => {
    const tc = parseSingleToolCallPayload(inner, ++idx);
    if (tc) {
      toolCalls.push(tc);
      return '';
    }
    return full;
  });

  // Fallback for fenced ```tool_call or ```json blocks if model omitted XML tags
  if (toolCalls.length === 0) {
    cleaned = cleaned.replace(/```(?:tool_call|json)\s*\n([\s\S]*?)\n```/gi, (full, inner) => {
      const tc = parseSingleToolCallPayload(inner, ++idx);
      if (tc) {
        toolCalls.push(tc);
        return '';
      }
      return full;
    });
  }

  return { cleaned: cleaned.trim(), toolCalls };
}

// Streaming splitter handling <think>...</think> AND <tool_call>...</tool_call> cleanly across token boundaries!
export class Qwen4StreamParser {
  constructor({ startInThink = false } = {}) {
    this.state = startInThink ? 'think' : 'text'; // 'text' | 'think' | 'tool_call'
    this.carry = '';
    this.toolBuf = '';
    this.fullContent = '';
    this.fullReasoning = '';
    this.toolCalls = [];
  }

  feed(chunk, { onText = null, onReasoning = null, onToolCall = null } = {}) {
    if (!chunk) return;
    let buf = this.carry + chunk;
    this.carry = '';

    while (buf.length > 0) {
      if (this.state === 'think') {
        const closeIdx = buf.indexOf('</think>');
        if (closeIdx >= 0) {
          const r = buf.slice(0, closeIdx);
          if (r) {
            this.fullReasoning += r;
            if (onReasoning) onReasoning(r);
          }
          buf = buf.slice(closeIdx + '</think>'.length);
          this.state = 'text';
          continue;
        }
        const partial = buf.lastIndexOf('<');
        if (partial >= 0 && buf.length - partial < '</think>'.length) {
          const safe = buf.slice(0, partial);
          if (safe) {
            this.fullReasoning += safe;
            if (onReasoning) onReasoning(safe);
          }
          this.carry = buf.slice(partial);
          return;
        }
        this.fullReasoning += buf;
        if (onReasoning) onReasoning(buf);
        return;
      }

      if (this.state === 'tool_call') {
        const closeIdx = buf.indexOf('</tool_call>');
        if (closeIdx >= 0) {
          this.toolBuf += buf.slice(0, closeIdx);
          const tc = parseSingleToolCallPayload(this.toolBuf, this.toolCalls.length + 1);
          if (tc) {
            this.toolCalls.push(tc);
            if (onToolCall) onToolCall(tc, this.toolCalls.length - 1);
          } else {
            // Unparseable block -> preserve as text so nothing is silently lost
            const rawBlock = `<tool_call>${this.toolBuf}</tool_call>`;
            this.fullContent += rawBlock;
            if (onText) onText(rawBlock);
          }
          this.toolBuf = '';
          buf = buf.slice(closeIdx + '</tool_call>'.length);
          this.state = 'text';
          continue;
        }
        const partial = buf.lastIndexOf('<');
        if (partial >= 0 && buf.length - partial < '</tool_call>'.length) {
          this.toolBuf += buf.slice(0, partial);
          this.carry = buf.slice(partial);
          return;
        }
        this.toolBuf += buf;
        return;
      }

      // state === 'text': watch for earliest of <think> or <tool_call>
      const thinkIdx = buf.indexOf('<think>');
      const tcIdx = buf.indexOf('<tool_call>');
      let nextIdx = -1;
      let nextKind = '';
      if (thinkIdx >= 0 && (tcIdx < 0 || thinkIdx < tcIdx)) {
        nextIdx = thinkIdx;
        nextKind = 'think';
      } else if (tcIdx >= 0) {
        nextIdx = tcIdx;
        nextKind = 'tool_call';
      }

      if (nextIdx >= 0) {
        const safe = buf.slice(0, nextIdx);
        if (safe) {
          this.fullContent += safe;
          if (onText) onText(safe);
        }
        const tagLen = nextKind === 'think' ? '<think>'.length : '<tool_call>'.length;
        buf = buf.slice(nextIdx + tagLen);
        this.state = nextKind;
        continue;
      }

      // Hold back trailing potential partial tag `<...` up to `<tool_call>`.length (11 chars)
      const partial = buf.lastIndexOf('<');
      if (partial >= 0 && buf.length - partial < '<tool_call>'.length) {
        const safe = buf.slice(0, partial);
        if (safe) {
          this.fullContent += safe;
          if (onText) onText(safe);
        }
        this.carry = buf.slice(partial);
        return;
      }

      this.fullContent += buf;
      if (onText) onText(buf);
      return;
    }
  }

  finish({ onText = null, onReasoning = null, onToolCall = null } = {}) {
    if (this.carry) {
      if (this.state === 'think') {
        this.fullReasoning += this.carry;
        if (onReasoning) onReasoning(this.carry);
      } else if (this.state === 'tool_call') {
        this.toolBuf += this.carry;
      } else {
        this.fullContent += this.carry;
        if (onText) onText(this.carry);
      }
      this.carry = '';
    }
    if (this.state === 'tool_call' && this.toolBuf) {
      const tc = parseSingleToolCallPayload(this.toolBuf, this.toolCalls.length + 1);
      if (tc) {
        this.toolCalls.push(tc);
        if (onToolCall) onToolCall(tc, this.toolCalls.length - 1);
      } else {
        this.fullContent += this.toolBuf;
        if (onText) onText(this.toolBuf);
      }
      this.toolBuf = '';
    }

    // Fallback check for fenced tool_call JSON if none parsed via XML tags
    if (this.toolCalls.length === 0 && this.fullContent.includes('```')) {
      const parsed = parseToolCallsFromText(this.fullContent);
      if (parsed.toolCalls.length > 0) {
        this.fullContent = parsed.cleaned;
        for (const tc of parsed.toolCalls) {
          this.toolCalls.push(tc);
          if (onToolCall) onToolCall(tc, this.toolCalls.length - 1);
        }
      }
    }

    return {
      content: this.fullContent.trim(),
      reasoning: this.fullReasoning.trim(),
      toolCalls: [...this.toolCalls],
    };
  }
}
