# Walrus Playground

A page that runs Walrus in the browser. The interpreter is compiled to
WebAssembly (without the JIT, which needs native code), and the editor's
highlighting, hover text and diagnostics come from the language server's
analysis, compiled in alongside it.

```bash
rustup target add wasm32-unknown-unknown
playground/build.sh                     # builds playground/dist
node playground/check.mjs               # runs every example in the wasm build
python3 -m http.server -d playground/dist
```

- `src/`: the WebAssembly module's exports (`run`, `analyze_source`,
  `hover`, `format`) and the highlighter.
- `web/`: the page. It has no dependencies or build step. Each run gets a
  fresh instance in a Web Worker, so Stop can terminate it.
- `examples/`: the programs in the Examples menu, listed in `index.json`.

The browser gives the playground no file system, sockets or processes:
`std/io`, `std/fs`, `std/process`, `std/net` and `std/http` report an
error there, `import` of another file fails, and `core.input` reads an
empty line. Printing, `std/math`, `std/time`, `std/async` and `std/regex`
work.

`.github/workflows/pages.yml` builds it and deploys it to GitHub Pages on
every push to `master`.
