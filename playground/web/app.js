// The Walrus playground: an editor highlighted by the language server's
// analysis, with hover and diagnostics, that runs programs in a worker.

const $ = (id) => document.getElementById(id);
const source = $("source");
const highlight = $("highlight");
const gutter = $("gutter");
const output = $("output");
const tooltip = $("tooltip");
const runButton = $("run");
const stopButton = $("stop");
const formatButton = $("format");
const shareButton = $("share");
const examplesSelect = $("examples");
const problems = $("problems");
const cursor = $("cursor");
const timing = $("timing");

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const STORAGE_KEY = "walrus-playground-source";
const INDENT = "    ";

// ---------------------------------------------------------------------------
// The language service: one long-lived instance for analysis, hover and
// formatting. Running programs gets a fresh instance in a worker instead.

let wasmModule = null;
let service = null;

async function loadModule() {
  const response = fetch("walrus_playground.wasm");
  wasmModule = WebAssembly.compileStreaming
    ? await WebAssembly.compileStreaming(response).catch(async () =>
        WebAssembly.compile(await (await fetch("walrus_playground.wasm")).arrayBuffer()))
    : await WebAssembly.compile(await (await response).arrayBuffer());
}

function createService() {
  let memory;
  const instance = new WebAssembly.Instance(wasmModule, {
    env: {
      walrus_output() {},
      walrus_now_ms: () => performance.now(),
      walrus_epoch_ms: () => Date.now(),
      walrus_exit() {
        throw new Error("exit");
      },
      walrus_panic(ptr, len) {
        console.error(decoder.decode(new Uint8Array(memory.buffer, ptr, len)));
      },
    },
  });
  memory = instance.exports.memory;
  instance.exports.init();
  const exports = instance.exports;
  return {
    call(name, text, ...args) {
      const bytes = encoder.encode(text);
      const ptr = exports.alloc(bytes.length);
      new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
      const status = exports[name](ptr, bytes.length, ...args);
      const result = decoder.decode(
        new Uint8Array(memory.buffer, exports.result_ptr(), exports.result_len()));
      return { status, result };
    },
  };
}

// A call that traps (a bug in the analysis) poisons the instance; start a
// new one next time rather than break the page.
function serviceCall(name, text, ...args) {
  try {
    service ??= createService();
    return service.call(name, text, ...args);
  } catch (error) {
    console.error(error);
    service = null;
    return null;
  }
}

// ---------------------------------------------------------------------------
// Highlighting

let analysis = { tokens: [], diagnostics: [] };
let runtimeError = null; // {start, end, message} from the last run

function escapeHtml(text) {
  return text.replace(/[&<>]/g, (c) => (c === "&" ? "&amp;" : c === "<" ? "&lt;" : "&gt;"));
}

function analyze(text) {
  const reply = serviceCall("analyze_source", text);
  if (!reply) return { tokens: [], diagnostics: [] };
  try {
    return JSON.parse(reply.result);
  } catch {
    return { tokens: [], diagnostics: [] };
  }
}

function allDiagnostics() {
  return runtimeError ? [...analysis.diagnostics, runtimeError] : analysis.diagnostics;
}

// Render the text as spans: one per token, split where a diagnostic's
// range starts or ends.
function render(text) {
  const diagnostics = allDiagnostics().map((d) => ({
    start: Math.min(d.start, text.length),
    end: Math.min(Math.max(d.end, d.start), text.length),
  }));
  const cuts = new Set([0, text.length]);
  for (const [start, end] of analysis.tokens) {
    if (end <= text.length) {
      cuts.add(start);
      cuts.add(end);
    }
  }
  for (const d of diagnostics) {
    cuts.add(d.start);
    cuts.add(d.end);
  }
  const points = [...cuts].sort((a, b) => a - b);

  let html = "";
  let token = 0;
  const tokens = analysis.tokens;
  for (let i = 0; i + 1 < points.length; i++) {
    const start = points[i];
    const end = points[i + 1];
    while (token < tokens.length && tokens[token][1] <= start) token++;
    const tok = tokens[token] && tokens[token][0] <= start ? tokens[token] : null;
    const classes = [];
    if (tok) {
      for (const part of tok[2].split(" ")) classes.push("t-" + part);
    }
    if (diagnostics.some((d) => d.start <= start && end <= d.end && d.start < d.end)) {
      classes.push("diag");
    }
    const piece = escapeHtml(text.slice(start, end));
    if (classes.length || tok) {
      const data = tok ? ` data-s="${tok[0]}" data-e="${tok[1]}"` : "";
      html += `<span class="${classes.join(" ")}"${data}>${piece}</span>`;
    } else {
      html += piece;
    }
  }
  // A diagnostic with an empty range (such as at the end of the input)
  // still gets a mark.
  for (const d of diagnostics) {
    if (d.start === d.end && d.start === text.length) {
      html += '<span class="diag-empty"></span>';
    }
  }
  // A trailing newline needs something after it to take up a line.
  highlight.innerHTML = `<span class="layer">${html}\n </span>`;
}

let gutterKey = "";
function renderGutter(text) {
  let lines = 1;
  for (let i = text.indexOf("\n"); i !== -1; i = text.indexOf("\n", i + 1)) lines++;
  const errorLines = [...new Set(allDiagnostics().map((d) => lineOf(text, d.start)))];
  // Rebuild only when the line count or the lines with errors change.
  const key = `${lines}|${errorLines.join(",")}`;
  if (key !== gutterKey) {
    gutterKey = key;
    const errors = new Set(errorLines);
    let html = "";
    for (let i = 1; i <= lines; i++) {
      html += errors.has(i) ? `<div class="has-error">${i}</div>` : `<div>${i}</div>`;
    }
    gutter.innerHTML = html;
    currentLine = 0;
  }
  syncScroll();
}

function lineOf(text, offset) {
  let line = 1;
  for (let i = 0; i < offset && i < text.length; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

function columnOf(text, offset) {
  return offset - text.lastIndexOf("\n", offset - 1);
}

function renderProblems() {
  const text = source.value;
  const list = allDiagnostics();
  if (!list.length) {
    problems.className = "ok";
    problems.textContent = "✓ No problems";
    problems.title = "";
    return;
  }
  const first = list[0];
  problems.className = "error";
  const where = `${lineOf(text, first.start)}:${columnOf(text, first.start)}`;
  const more = list.length > 1 ? ` (+${list.length - 1} more)` : "";
  problems.textContent = `✕ ${where} ${first.message}${more}`;
  problems.title = list.map((d) => `${lineOf(text, d.start)}:${columnOf(text, d.start)} ${d.message}`).join("\n");
  problems.onclick = () => {
    source.focus();
    source.setSelectionRange(first.start, Math.max(first.start, first.end));
    revealSelection();
  };
}

function refresh() {
  const text = source.value;
  analysis = analyze(text);
  render(text);
  renderGutter(text);
  renderProblems();
  updateCursor();
}

let refreshQueued = false;
function queueRefresh() {
  if (refreshQueued) return;
  refreshQueued = true;
  requestAnimationFrame(() => {
    refreshQueued = false;
    refresh();
  });
}

function syncScroll() {
  highlight.scrollTop = source.scrollTop;
  highlight.scrollLeft = source.scrollLeft;
  gutter.scrollTop = source.scrollTop;
}

let currentLine = 0;
function updateCursor() {
  const text = source.value;
  const at = source.selectionStart;
  const line = lineOf(text, at);
  cursor.textContent = `Ln ${line}, Col ${columnOf(text, at)}`;
  if (line !== currentLine) {
    gutter.children[currentLine - 1]?.classList.remove("current");
    gutter.children[line - 1]?.classList.add("current");
    currentLine = line;
  }
}

function revealSelection() {
  // Let the browser scroll the caret into view.
  source.blur();
  source.focus();
}

// ---------------------------------------------------------------------------
// Editing

function insertText(text) {
  // execCommand keeps the browser's undo history; fall back if it is gone.
  if (!document.execCommand("insertText", false, text)) {
    source.setRangeText(text, source.selectionStart, source.selectionEnd, "end");
    queueRefresh();
  }
}

function replaceAll(text) {
  source.focus();
  source.select();
  if (!document.execCommand("insertText", false, text)) source.value = text;
  queueRefresh();
}

function lineStart(text, offset) {
  return text.lastIndexOf("\n", offset - 1) + 1;
}

source.addEventListener("keydown", (event) => {
  const text = source.value;
  const { selectionStart: start, selectionEnd: end } = source;
  const mod = event.ctrlKey || event.metaKey;

  if (mod && event.key === "Enter") {
    event.preventDefault();
    run();
  } else if (event.key === "Escape" && running) {
    stop();
  } else if (event.shiftKey && event.altKey && (event.key === "F" || event.key === "f")) {
    event.preventDefault();
    format();
  } else if (event.key === "Tab" && !mod && !event.altKey) {
    event.preventDefault();
    const first = lineStart(text, start);
    if (start === end && !event.shiftKey) {
      const column = start - first;
      insertText(" ".repeat(INDENT.length - (column % INDENT.length)));
      return;
    }
    // Indent or dedent every selected line.
    const last = end > start && text[end - 1] === "\n" ? end - 1 : end;
    const block = text.slice(first, last);
    const changed = event.shiftKey
      ? block.replace(/^( {1,4}|\t)/gm, "")
      : block.replace(/^/gm, INDENT);
    source.setSelectionRange(first, last);
    insertText(changed);
    source.setSelectionRange(first, first + changed.length);
  } else if (event.key === "Enter" && !mod && !event.shiftKey && !event.altKey) {
    event.preventDefault();
    const first = lineStart(text, start);
    const line = text.slice(first, start);
    let indent = line.match(/^\s*/)[0];
    const before = line.trimEnd();
    const after = text.slice(end).match(/^[^\n]*/)[0].trimStart();
    const opens = /[{[(]$/.test(before);
    if (opens) indent += INDENT;
    if (opens && /^[}\])]/.test(after)) {
      // Between a pair of brackets: put the closing one on its own line.
      const outer = indent.slice(INDENT.length);
      insertText("\n" + indent + "\n" + outer);
      const caret = start + 1 + indent.length;
      source.setSelectionRange(caret, caret);
    } else {
      insertText("\n" + indent);
    }
  } else if (event.key === "}" && start === end) {
    // Dedent a closing brace typed on an otherwise empty line.
    const first = lineStart(text, start);
    const line = text.slice(first, start);
    if (/^\s+$/.test(line) && line.length >= INDENT.length) {
      event.preventDefault();
      source.setSelectionRange(first, start);
      insertText(line.slice(INDENT.length) + "}");
    }
  } else if (event.key === "Backspace" && start === end && start > 0) {
    // Delete a whole indent step in leading whitespace.
    const first = lineStart(text, start);
    const line = text.slice(first, start);
    if (/^ +$/.test(line)) {
      event.preventDefault();
      const remove = ((line.length - 1) % INDENT.length) + 1;
      source.setSelectionRange(start - remove, start);
      insertText("");
    }
  } else if (mod && event.key === "/") {
    event.preventDefault();
    toggleComment();
  }
});

function toggleComment() {
  const text = source.value;
  const start = source.selectionStart;
  const end = source.selectionEnd;
  const first = lineStart(text, start);
  const last = end > start && text[end - 1] === "\n" ? end - 1 : end;
  const lastEnd = text.indexOf("\n", last) === -1 ? text.length : text.indexOf("\n", last);
  const block = text.slice(first, lastEnd);
  const lines = block.split("\n");
  const commented = lines.filter((l) => l.trim()).every((l) => /^\s*\/\//.test(l));
  const changed = commented
    ? lines.map((l) => l.replace(/^(\s*)\/\/ ?/, "$1")).join("\n")
    : lines.map((l) => (l.trim() ? l.replace(/^(\s*)/, "$1// ") : l)).join("\n");
  source.setSelectionRange(first, lastEnd);
  insertText(changed);
  source.setSelectionRange(first, first + changed.length);
}

source.addEventListener("input", () => {
  runtimeError = null;
  queueRefresh();
  saveSoon();
});
source.addEventListener("scroll", syncScroll);
source.addEventListener("keyup", updateCursor);
source.addEventListener("click", updateCursor);
source.addEventListener("select", updateCursor);

let saveTimer = 0;
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try {
      localStorage.setItem(STORAGE_KEY, source.value);
    } catch {}
  }, 300);
}

// ---------------------------------------------------------------------------
// Hover: the token under the mouse is a span of the highlight layer, under
// the textarea, so ask the browser for every element at that point.

let hoverTimer = 0;
let hovered = null;
let lastHoverKey = "";

function hideTooltip() {
  tooltip.hidden = true;
  lastHoverKey = "";
  if (hovered) hovered.classList.remove("hovered");
  hovered = null;
}

source.addEventListener("mousemove", (event) => {
  clearTimeout(hoverTimer);
  const { clientX: x, clientY: y } = event;
  hoverTimer = setTimeout(() => showHover(x, y), 250);
});
source.addEventListener("mouseleave", () => {
  clearTimeout(hoverTimer);
  hideTooltip();
});
source.addEventListener("keydown", hideTooltip);
source.addEventListener("scroll", hideTooltip);

function spanAt(x, y) {
  for (const element of document.elementsFromPoint(x, y)) {
    if (element.parentElement?.classList.contains("layer") && element.tagName === "SPAN") return element;
    if (element === highlight) break;
  }
  return null;
}

function showHover(x, y) {
  const span = spanAt(x, y);
  if (!span) {
    hideTooltip();
    return;
  }
  const text = source.value;
  const start = Number(span.dataset.s ?? -1);
  const key = `${start}:${span.textContent}`;
  if (key === lastHoverKey && !tooltip.hidden) return;

  let html = "";
  if (start >= 0) {
    const reply = serviceCall("hover", text, start);
    if (reply && reply.result) {
      try {
        html += markdown(JSON.parse(reply.result).markdown);
      } catch {}
    }
  }
  // Diagnostics under the mouse
  const rect = span.getBoundingClientRect();
  const offset = start >= 0 ? start : null;
  const here = allDiagnostics().filter((d) =>
    span.classList.contains("diag") &&
    (offset === null || (d.start <= offset + span.textContent.length && offset <= Math.max(d.end, d.start))));
  for (const d of here) {
    if (html) html += "<hr>";
    html += `<p class="tip-error">${escapeHtml(d.message)}</p>`;
  }
  if (!html) {
    hideTooltip();
    return;
  }
  if (hovered) hovered.classList.remove("hovered");
  hovered = span;
  span.classList.add("hovered");
  lastHoverKey = key;
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const tip = tooltip.getBoundingClientRect();
  let top = rect.bottom + 6;
  if (top + tip.height > window.innerHeight - 8) top = rect.top - tip.height - 6;
  const left = Math.max(8, Math.min(rect.left, window.innerWidth - tip.width - 8));
  tooltip.style.top = `${Math.max(8, top)}px`;
  tooltip.style.left = `${left}px`;
}

// Just enough Markdown for hover text: fenced code, inline code, bold.
function markdown(text) {
  const parts = text.split(/```(?:\w+)?\n?([\s\S]*?)```/);
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      html += `<pre>${highlightSnippet(parts[i].replace(/\n$/, ""))}</pre>`;
    } else {
      for (const para of parts[i].split(/\n{2,}/)) {
        const trimmed = para.trim();
        if (!trimmed) continue;
        // Set code spans aside first: they can hold `*`.
        const codes = [];
        let inline = escapeHtml(trimmed)
          .replace(/`([^`]+)`/g, (_, code) => `\u0000${codes.push(code) - 1}\u0000`)
          .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
          .replace(/\n/g, "<br>")
          .replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`);
        html += `<p>${inline}</p>`;
      }
    }
  }
  return html;
}

function highlightSnippet(code) {
  const reply = serviceCall("analyze_source", code);
  let tokens = [];
  try {
    tokens = JSON.parse(reply.result).tokens;
  } catch {}
  let html = "";
  let at = 0;
  for (const [start, end, cls] of tokens) {
    html += escapeHtml(code.slice(at, start));
    // A lone signature is not a valid program: colour names lexically.
    const kind = cls.split(" ")[0];
    const shown = kind === "variable" && /^[A-Z]/.test(code.slice(start, end)) ? "struct" : kind;
    html += `<span class="t-${shown}">${escapeHtml(code.slice(start, end))}</span>`;
    at = end;
  }
  return html + escapeHtml(code.slice(at));
}

// ---------------------------------------------------------------------------
// Running programs

let worker = null;
let running = false;
let runTimer = 0;

function newWorker() {
  worker = new Worker("worker.js");
  worker.onmessage = onWorkerMessage;
}

function appendOutput(text, className) {
  if (className) {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    output.append(span);
  } else {
    output.append(text);
  }
  output.scrollTop = output.scrollHeight;
}

function setRunning(value) {
  running = value;
  runButton.hidden = value;
  stopButton.hidden = !value;
  timing.classList.toggle("running", value);
  output.classList.toggle("running", value);
  if (!value) clearInterval(runTimer);
}

function run() {
  if (!wasmModule) return;
  if (running) stop(true);
  output.textContent = "";
  runtimeError = null;
  refresh();
  const started = performance.now();
  timing.textContent = "running…";
  runTimer = setInterval(() => {
    timing.textContent = `running… ${((performance.now() - started) / 1000).toFixed(1)}s`;
  }, 100);
  setRunning(true);
  worker.postMessage({
    module: wasmModule,
    source: source.value,
    seed: (Math.random() * 2 ** 32) >>> 0,
  });
}

function stop(quiet) {
  if (!running) return;
  worker.terminate();
  newWorker();
  setRunning(false);
  if (!quiet) {
    appendOutput("\n[stopped]\n", "note");
    timing.textContent = "stopped";
  }
}

function onWorkerMessage({ data }) {
  switch (data.type) {
    case "output":
      appendOutput(data.text);
      return;
    case "done":
      break;
    case "exit":
      appendOutput(`\n[exited with code ${data.code}]\n`, "exit");
      break;
    case "error": {
      if (output.textContent && !output.textContent.endsWith("\n")) appendOutput("\n");
      output.append(ansiToHtml(data.report));
      output.scrollTop = output.scrollHeight;
      if (data.start != null) {
        const firstLine = data.report.replace(/\x1b\[[0-9;]*m/g, "").split("\n")[0];
        runtimeError = {
          start: data.start,
          end: Math.max(data.end, data.start),
          message: firstLine.replace(/^Error:\s*/, ""),
        };
        refresh();
      }
      break;
    }
    case "crash":
      appendOutput(`\n[the interpreter crashed: ${data.message}]\n`, "crash");
      worker.terminate();
      newWorker();
      break;
  }
  setRunning(false);
  timing.textContent = formatElapsed(data.elapsed);
}

function formatElapsed(ms) {
  return ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

// The error reports use ANSI colours; turn them into spans.
function xterm256(n) {
  const base = ["#000000", "#cd3131", "#0dbc79", "#e5e510", "#2472c8", "#bc3fbc", "#11a8cd", "#e5e5e5",
    "#666666", "#f14c4c", "#23d18b", "#f5f543", "#3b8eea", "#d670d6", "#29b8db", "#ffffff"];
  if (n < 16) return base[n];
  if (n < 232) {
    const i = n - 16;
    const level = (v) => (v === 0 ? 0 : 55 + v * 40);
    return `rgb(${level(Math.floor(i / 36))}, ${level(Math.floor(i / 6) % 6)}, ${level(i % 6)})`;
  }
  const gray = 8 + (n - 232) * 10;
  return `rgb(${gray}, ${gray}, ${gray})`;
}

function ansiToHtml(text) {
  const fragment = document.createDocumentFragment();
  let color = null;
  let bold = false;
  const parts = text.split(/\x1b\[([0-9;]*)m/);
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      const codes = parts[i].split(";").map(Number);
      for (let j = 0; j < codes.length; j++) {
        const code = codes[j];
        if (code === 0 || parts[i] === "") {
          color = null;
          bold = false;
        } else if (code === 1) bold = true;
        else if (code === 22) bold = false;
        else if (code === 39) color = null;
        else if (code >= 30 && code <= 37) color = xterm256(code - 30 + 8); // bright reads better on dark
        else if (code >= 90 && code <= 97) color = xterm256(code - 90 + 8);
        else if (code === 38 && codes[j + 1] === 5) {
          color = xterm256(codes[j + 2]);
          j += 2;
        }
      }
    } else if (parts[i]) {
      const span = document.createElement("span");
      span.textContent = parts[i];
      if (color) span.style.color = color;
      if (bold) span.style.fontWeight = "600";
      fragment.append(span);
    }
  }
  return fragment;
}

// ---------------------------------------------------------------------------
// Format and share

function format() {
  const reply = serviceCall("format", source.value);
  if (!reply) return;
  if (reply.status === 0) {
    if (reply.result !== source.value) {
      const at = source.selectionStart;
      replaceAll(reply.result);
      source.setSelectionRange(Math.min(at, reply.result.length), Math.min(at, reply.result.length));
    }
    toast("Formatted");
  } else {
    toast(`Can't format: ${reply.result}`);
  }
}

async function compress(text) {
  const bytes = encoder.encode(text);
  if (typeof CompressionStream === "undefined") return "t" + toBase64Url(bytes);
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw"));
  return "z" + toBase64Url(new Uint8Array(await new Response(stream).arrayBuffer()));
}

async function decompress(code) {
  const bytes = fromBase64Url(code.slice(1));
  if (code[0] === "t") return decoder.decode(bytes);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return decoder.decode(await new Response(stream).arrayBuffer());
}

function toBase64Url(bytes) {
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text) {
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

async function share() {
  const code = await compress(source.value);
  const url = `${location.origin}${location.pathname}#code=${code}`;
  history.replaceState(null, "", url);
  try {
    await navigator.clipboard.writeText(url);
    toast("Link copied");
  } catch {
    toast("Link in the address bar");
  }
}

let toastTimer = 0;
function toast(message) {
  let element = document.querySelector(".toast");
  if (!element) {
    element = document.createElement("div");
    element.className = "toast";
    element.setAttribute("role", "status");
    document.body.append(element);
  }
  element.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.remove(), 1800);
}

// ---------------------------------------------------------------------------
// Examples

let examples = [];

async function loadExample(file) {
  const text = await (await fetch(`examples/${file}`)).text();
  setSource(text);
  history.replaceState(null, "", `${location.pathname}#example=${file.replace(/\.walrus$/, "")}`);
}

function setSource(text) {
  source.value = text;
  source.setSelectionRange(0, 0);
  source.scrollTop = 0;
  source.scrollLeft = 0;
  runtimeError = null;
  output.textContent = "";
  timing.textContent = "";
  refresh();
  saveSoon();
}

examplesSelect.addEventListener("change", async () => {
  const file = examplesSelect.value;
  if (!file) return;
  await loadExample(file);
  run();
});

// ---------------------------------------------------------------------------
// Start up

runButton.addEventListener("click", run);
stopButton.addEventListener("click", () => stop());
formatButton.addEventListener("click", format);
shareButton.addEventListener("click", share);

async function initialSource() {
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has("code")) {
    try {
      return { text: await decompress(hash.get("code")) };
    } catch (error) {
      console.error(error);
    }
  }
  if (hash.has("example")) {
    const file = `${hash.get("example")}.walrus`;
    if (examples.some((e) => e.file === file)) return { file };
  }
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved && saved.trim()) return { text: saved };
  return { file: examples[0]?.file };
}

async function start() {
  examples = await (await fetch("examples/index.json")).json();
  examplesSelect.innerHTML =
    '<option value="">Examples…</option>' +
    examples.map((e) => `<option value="${e.file}">${escapeHtml(e.title)}</option>`).join("");

  await loadModule();
  newWorker();
  runButton.disabled = false;
  formatButton.disabled = false;

  const initial = await initialSource();
  if (initial.file) {
    examplesSelect.value = initial.file;
    await loadExample(initial.file);
    run();
  } else {
    setSource(initial.text ?? "");
  }
  source.focus();
}

start().catch((error) => {
  console.error(error);
  problems.className = "error";
  problems.textContent = `Couldn't load the playground: ${error.message}`;
});
