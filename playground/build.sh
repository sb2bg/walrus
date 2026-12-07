#!/bin/sh
# Build the playground into playground/dist: the interpreter compiled to
# WebAssembly, the page and the examples. Serve that directory over HTTP to
# try it, e.g. `python3 -m http.server -d playground/dist`.
set -eu
cd "$(dirname "$0")"

cargo build --release
rm -rf dist
mkdir -p dist/examples
cp web/* dist/
cp target/wasm32-unknown-unknown/release/walrus_playground.wasm dist/
cp examples/*.walrus examples/index.json dist/examples/
echo "built playground/dist"
