#!/usr/bin/env bash
# Builds the wasm module into web/pkg. Needs: rustup target add
# wasm32-unknown-unknown, and wasm-pack (cargo install wasm-pack).
set -euo pipefail
cd "$(dirname "$0")/.."

wasm-pack build wasm --target web --profile wasm-release --out-dir ../web/pkg --no-pack
# wasm-pack drops a `*` .gitignore into the output; the Space upload must
# include these files, and the repo root .gitignore already ignores web/pkg.
rm -f web/pkg/.gitignore

ls -l web/pkg/*.wasm
