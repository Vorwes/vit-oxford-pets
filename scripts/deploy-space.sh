#!/usr/bin/env bash
# Builds the page and uploads it to the static Space. Needs `hf auth login`
# with a write token for the namespace.
#
#   scripts/deploy-space.sh [space_id]     (default: Vorwes/vit-pet-classifier)
set -euo pipefail
cd "$(dirname "$0")/.."
SPACE="${1:-Vorwes/vit-pet-classifier}"

scripts/build-web.sh

hf repos create "$SPACE" --repo-type space --space-sdk static --public --exist-ok
# Only the page files are uploaded; stale files under pkg/ and examples/ are
# removed in the same commit.
hf upload "$SPACE" web . --repo-type space \
  --include index.html --include style.css --include app.js --include worker.js --include download.js \
  --include README.md --include "examples/*" --include "pkg/*" \
  --delete "pkg/*" --delete "examples/*" \
  --commit-message "Deploy from $(git rev-parse --short HEAD)"

echo "Deployed: https://huggingface.co/spaces/$SPACE"
