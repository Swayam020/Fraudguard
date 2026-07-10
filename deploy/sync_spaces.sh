#!/usr/bin/env bash
# Assemble a Hugging Face Space working tree from this repo and push it.
#
# Usage:
#   deploy/sync_spaces.sh api       https://huggingface.co/spaces/<user>/fraudguard-api
#   deploy/sync_spaces.sh dashboard https://huggingface.co/spaces/<user>/fraudguard-dashboard
#
# Auth: run `huggingface-cli login` first (git credential helper), or embed a
# write token in the URL as https://<user>:<token>@huggingface.co/spaces/...
set -euo pipefail

TARGET="${1:?usage: sync_spaces.sh <api|dashboard> <space-git-url>}"
SPACE_URL="${2:?provide the Space git remote URL}"

# Validate the target BEFORE any slow/network work (clone), so bad args and the
# not-yet-implemented dashboard path fail fast.
case "$TARGET" in
  api) ;;
  dashboard)
    echo "dashboard sync is implemented in Milestone 7.2" >&2
    exit 2
    ;;
  *)
    echo "unknown target: $TARGET (expected 'api' or 'dashboard')" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo ">> cloning $SPACE_URL"
git clone "$SPACE_URL" "$WORK"
cd "$WORK"
git lfs install --local

# target is guaranteed 'api' here (validated above)
git lfs track "*.pt" "*.parquet"
cp "$REPO_ROOT/Dockerfile" .
cp "$REPO_ROOT/.dockerignore" .
cp "$REPO_ROOT/requirements-serving.txt" .
cp "$REPO_ROOT/pyproject.toml" .
cp "$REPO_ROOT/deploy/hf-api/README.md" README.md
rm -rf src && cp -r "$REPO_ROOT/src" src
mkdir -p data/processed/graph
cp "$REPO_ROOT/data/processed/graph/hetero_data.pt"        data/processed/graph/
cp "$REPO_ROOT/data/processed/graph/hetero_gat_best.pt"    data/processed/graph/
cp "$REPO_ROOT/data/processed/graph/account_id_map.parquet" data/processed/graph/
cp "$REPO_ROOT/data/processed/paysim_200k_features.parquet" data/processed/

git add -A
if git diff --cached --quiet; then
  echo ">> nothing changed; Space already up to date"
else
  git commit -m "deploy: sync $TARGET from fraudguard@$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
fi
echo ">> pushing to Space"
git push
echo ">> done"
