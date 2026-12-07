// Runs one Walrus program in a fresh instance of the interpreter, so the
// page stays responsive and Stop can simply terminate this worker.

const decoder = new TextDecoder();
const encoder = new TextEncoder();

class Exit {
  constructor(code) {
    this.code = code;
  }
}

let pending = "";
let lastFlush = 0;

function flush() {
  if (pending) {
    postMessage({ type: "output", text: pending });
    pending = "";
  }
  lastFlush = performance.now();
}

onmessage = async ({ data: { module, source, seed } }) => {
  let memory;
  const read = (ptr, len) => decoder.decode(new Uint8Array(memory.buffer, ptr, len));
  let panic = null;

  const instance = await WebAssembly.instantiate(module, {
    env: {
      walrus_output(ptr, len) {
        pending += read(ptr, len);
        // Send output in batches: a message per print would flood the page.
        if (pending.length > 65536 || performance.now() - lastFlush > 40) flush();
      },
      walrus_now_ms: () => performance.now(),
      walrus_epoch_ms: () => Date.now(),
      walrus_exit(code) {
        throw new Exit(code);
      },
      walrus_panic(ptr, len) {
        panic = read(ptr, len);
      },
    },
  });
  const exports = instance.exports;
  memory = exports.memory;
  exports.init();

  const bytes = encoder.encode(source);
  const ptr = exports.alloc(bytes.length);
  new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);

  lastFlush = performance.now();
  const started = performance.now();
  let result;
  try {
    const status = exports.run(ptr, bytes.length, seed);
    if (status === 0) {
      result = { type: "done" };
    } else {
      const json = read(exports.result_ptr(), exports.result_len());
      result = { type: "error", ...JSON.parse(json) };
    }
  } catch (error) {
    if (error instanceof Exit) {
      result = { type: "exit", code: error.code };
    } else {
      result = { type: "crash", message: panic || String(error) };
    }
  }
  flush();
  postMessage({ ...result, elapsed: performance.now() - started });
};
