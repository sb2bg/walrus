// Run every example through the WebAssembly build, as the page does, and
// fail if one reports an error or has a problem the editor would show.
// Usage: node playground/check.mjs (after building).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const wasm = path.join(here, "target/wasm32-unknown-unknown/release/walrus_playground.wasm");
const module = new WebAssembly.Module(fs.readFileSync(wasm));
const encoder = new TextEncoder();
const decoder = new TextDecoder();

function call(name, text, ...args) {
  let memory;
  let output = "";
  const instance = new WebAssembly.Instance(module, {
    env: {
      walrus_output: (ptr, len) => (output += decoder.decode(new Uint8Array(memory.buffer, ptr, len))),
      walrus_now_ms: () => performance.now(),
      walrus_epoch_ms: () => Date.now(),
      walrus_exit: (code) => {
        throw new Error(`exit(${code})`);
      },
      walrus_panic: (ptr, len) => {
        throw new Error(decoder.decode(new Uint8Array(memory.buffer, ptr, len)));
      },
    },
  });
  memory = instance.exports.memory;
  instance.exports.init();
  const bytes = encoder.encode(text);
  const ptr = instance.exports.alloc(bytes.length);
  new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
  const status = instance.exports[name](ptr, bytes.length, ...args);
  const result = decoder.decode(
    new Uint8Array(memory.buffer, instance.exports.result_ptr(), instance.exports.result_len()));
  return { status, result, output };
}

const examples = JSON.parse(fs.readFileSync(path.join(here, "examples/index.json"), "utf8"));
let failed = 0;
for (const { file } of examples) {
  const text = fs.readFileSync(path.join(here, "examples", file), "utf8");
  const problems = [];
  const { diagnostics } = JSON.parse(call("analyze_source", text).result);
  for (const d of diagnostics) problems.push(`problem at ${d.start}: ${d.message}`);
  const run = call("run", text, 1);
  if (run.status !== 0) problems.push(JSON.parse(run.result).report.replace(/\x1b\[[0-9;]*m/g, ""));
  if (!run.output.trim()) problems.push("printed nothing");
  if (problems.length) {
    failed++;
    console.log(`FAIL ${file}\n  ${problems.join("\n  ")}`);
  } else {
    console.log(`ok   ${file}`);
  }
}
process.exit(failed ? 1 : 0);
