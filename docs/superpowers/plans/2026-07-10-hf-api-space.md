# FraudGuard API on Hugging Face Spaces — Implementation Plan (Milestone 7.1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy the existing FastAPI scoring service as a public Hugging Face Docker Space with a live, verifiable `/health` and `/score`.

**Architecture:** Reuse the repo's existing `Dockerfile` + `requirements-serving.txt` unchanged. A new `deploy/` directory holds the Space's HF-metadata `README.md` and a re-runnable `sync_spaces.sh` that assembles a clean Space working tree (code + the 4 gitignored model artifacts via Git LFS) and pushes it to the Space git remote. HF builds the Docker image and serves it on `app_port: 8000`.

**Tech Stack:** Hugging Face Spaces (Docker SDK), `huggingface_hub` (Space creation + auth), Git LFS, existing FastAPI/uvicorn/torch-geometric stack.

## Global Constraints

- Python **3.12** (base image `python:3.12-slim`, matches repo).
- API listens on port **8000**; the Space declares `app_port: 8000` — do **not** change the Dockerfile's `--port 8000` / `EXPOSE 8000`.
- The 4 model artifacts are **gitignored in the main repo**; they must be committed into the Space repo via **Git LFS** (`*.pt`, `*.parquet`):
  - `data/processed/graph/hetero_data.pt` (22 MB)
  - `data/processed/graph/hetero_gat_best.pt` (220 KB)
  - `data/processed/graph/account_id_map.parquet` (3.6 MB)
  - `data/processed/paysim_200k_features.parquet` (9.3 MB)
- `sync_spaces.sh` must be **re-runnable** and must **not hardcode secrets or the HF username** — take them as arguments/env.
- Commits: conventional-commit messages. The repo's black/ruff pre-commit hook reformats-then-aborts the first attempt on Python files — re-run the same `git add && git commit`. (Shell/markdown-only commits usually pass first try.)
- Verification methodology: the fraud-like preset must score ≈ **0.989** and benign ≈ **0.000008**, matching `inference.py` `_demo()`.

---

### Task 1: API Space HF-metadata README

**Files:**
- Create: `deploy/hf-api/README.md`

**Interfaces:**
- Produces: the file `deploy/hf-api/README.md`, copied verbatim to the Space repo root as `README.md` by `sync_spaces.sh` (Task 2). Must begin with an HF YAML front-matter block declaring `sdk: docker` and `app_port: 8000`.

- [ ] **Step 1: Write the Space README with HF metadata**

Create `deploy/hf-api/README.md`:

```markdown
---
title: FraudGuard API
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# FraudGuard scoring API

FastAPI service that scores a single PaySim-style transaction for fraud with a
heterogeneous Graph Attention Network (dynamic node insertion at inference).

**Endpoints**
- `GET /health` — service status + the deployed checkpoint's validation PR-AUC.
- `POST /score` — fraud probability for one raw transaction (see `/docs`).
- `/docs` — interactive Swagger UI.

**Note:** free Spaces sleep after inactivity. The first request after a sleep
takes ~30 s while the model graph (~700 MB RAM) loads; subsequent requests are
fast.

Source: https://github.com/Swayam020/fraudguard
```

- [ ] **Step 2: Verify the front-matter parses as YAML**

Run:
```bash
python -c "import yaml,sys; d=yaml.safe_load(open('deploy/hf-api/README.md').read().split('---')[1]); assert d['sdk']=='docker' and d['app_port']==8000, d; print('ok', d)"
```
Expected: `ok {...'sdk': 'docker', 'app_port': 8000...}`

- [ ] **Step 3: Commit**

```bash
git add deploy/hf-api/README.md
git commit -m "deploy: HF Space metadata README for the FraudGuard API"
```

---

### Task 2: `sync_spaces.sh` — assemble and push the API Space

**Files:**
- Create: `deploy/sync_spaces.sh`

**Interfaces:**
- Consumes: `deploy/hf-api/README.md` (Task 1); the repo's `Dockerfile`, `.dockerignore`, `requirements-serving.txt`, `pyproject.toml`, `src/`, and the 4 artifacts under `data/processed/`.
- Produces: an executable script invoked as `deploy/sync_spaces.sh api <space-git-url>` that clones the Space, stages the API tree with LFS, commits, and pushes. (A `dashboard` branch of the `case` is added in Milestone 7.2 — for now it may be a stub that errors.)

- [ ] **Step 1: Write the sync script**

Create `deploy/sync_spaces.sh`:

```bash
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

REPO_ROOT="$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo ">> cloning $SPACE_URL"
git clone "$SPACE_URL" "$WORK"
cd "$WORK"
git lfs install --local

case "$TARGET" in
  api)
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
    ;;
  dashboard)
    echo "dashboard sync is implemented in Milestone 7.2" >&2
    exit 2
    ;;
  *)
    echo "unknown target: $TARGET (expected 'api' or 'dashboard')" >&2
    exit 2
    ;;
esac

git add -A
if git diff --cached --quiet; then
  echo ">> nothing changed; Space already up to date"
else
  git commit -m "deploy: sync $TARGET from fraudguard@$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
fi
echo ">> pushing to Space"
git push
echo ">> done"
```

- [ ] **Step 2: Make it executable and syntax-check**

Run:
```bash
chmod +x deploy/sync_spaces.sh
bash -n deploy/sync_spaces.sh && echo "syntax ok"
```
Expected: `syntax ok`

- [ ] **Step 3: Verify the dashboard stub and arg-guards fail cleanly**

Run:
```bash
deploy/sync_spaces.sh dashboard https://example.invalid/x; echo "exit=$?"
```
Expected: prints `dashboard sync is implemented in Milestone 7.2` and `exit=2` (no clone attempted).

- [ ] **Step 4: Commit**

```bash
git add deploy/sync_spaces.sh
git commit -m "deploy: re-runnable HF Space sync script (API path)"
```

---

### Task 3: Verify the API image locally before any push

**Files:**
- None created. Verification-only against the existing repo `Dockerfile`.

**Interfaces:**
- Consumes: repo `Dockerfile`, `.dockerignore`, artifacts. Confirms the image the Space will build serves correctly on port 8000 with the expected demo scores.

- [ ] **Step 1: Build the image from repo root**

Run:
```bash
docker build -t fraudguard-hf-api .
```
Expected: build succeeds (~380 MB image). If build fails, stop and fix before proceeding — the Space build would fail identically.

- [ ] **Step 2: Run the container on 8000 (matches `app_port`)**

Run:
```bash
docker run -d --name fg-hf -p 8000:8000 fraudguard-hf-api
# give the lifespan hook time to load the scorer
for i in $(seq 1 30); do curl -sf localhost:8000/health >/dev/null && break; sleep 2; done
curl -s localhost:8000/health
```
Expected: JSON with a `"status"` field and the deployed val PR-AUC.

- [ ] **Step 3: Verify the two demo scores round-trip**

Run:
```bash
curl -s -X POST localhost:8000/score -H 'content-type: application/json' \
  -d '{"step":10,"type":"TRANSFER","amount":850000.0,"nameOrig":"C000000001","oldbalanceOrg":850000.0,"newbalanceOrig":0.0,"nameDest":"C000000002","oldbalanceDest":0.0,"newbalanceDest":0.0}'
```
Expected: a JSON body whose fraud probability is ≈ **0.989** (fraud-like preset). Then run the benign preset and expect ≈ **0.000008**:
```bash
curl -s -X POST localhost:8000/score -H 'content-type: application/json' \
  -d '{"step":10,"type":"PAYMENT","amount":1500.0,"nameOrig":"C000000003","oldbalanceOrg":40000.0,"newbalanceOrig":38500.0,"nameDest":"M000000004","oldbalanceDest":0.0,"newbalanceDest":0.0}'
```
> These are the exact `_demo()` inputs from `src/fraudguard/serving/inference.py` (verified). The pass criterion is matching `_demo()`'s printed probabilities.

- [ ] **Step 4: Tear down**

Run:
```bash
docker rm -f fg-hf
```
Expected: container removed. No commit (verification-only task).

---

### Task 4: Provision HF auth + create the Space (user-gated)

**Files:**
- None created.

**Interfaces:**
- Produces: an empty Docker Space at `https://huggingface.co/spaces/<user>/fraudguard-api` and working git push auth, consumed by Task 5.

- [ ] **Step 1: STOP — obtain the HF prerequisite from the user**

Do not proceed until the user has provided **one** of:
- run `huggingface-cli login` in this environment (paste a write token), OR
- given an HF username + a write token to use.

Announce this gate explicitly and wait. Record the HF username as `$HF_USER` for the following steps.

- [ ] **Step 2: Confirm auth works**

Run:
```bash
python -c "from huggingface_hub import whoami; print(whoami()['name'])"
```
Expected: prints the HF username. If it errors, auth is not set up — return to Step 1.

- [ ] **Step 3: Create the Docker Space (idempotent)**

Run (substituting the real username):
```bash
python -c "
from huggingface_hub import create_repo
url = create_repo('fraudguard-api', repo_type='space', space_sdk='docker', exist_ok=True)
print(url)
"
```
Expected: prints the Space URL `https://huggingface.co/spaces/<user>/fraudguard-api`. No commit.

---

### Task 5: Push and verify the live API

**Files:**
- None created.

**Interfaces:**
- Consumes: Tasks 1–4 (README, sync script, verified image, created Space + auth).
- Produces: a live, public API at `https://<user>-fraudguard-api.hf.space` — the input URL for Milestone 7.2.

- [ ] **Step 1: Sync the API tree to the Space**

Run (substitute the real username; if using a token-in-URL, include it):
```bash
deploy/sync_spaces.sh api https://huggingface.co/spaces/$HF_USER/fraudguard-api
```
Expected: `>> done`. The LFS artifacts upload (may take a minute on the parquet/pt files).

- [ ] **Step 2: Poll the Space build to running**

The Space builds automatically on push. Poll its runtime state:
```bash
python -c "
from huggingface_hub import HfApi
import time
api=HfApi(); rid='$HF_USER/fraudguard-api'
for _ in range(60):
    st=api.get_space_runtime(rid).stage
    print(st)
    if st in ('RUNNING','RUNNING_APP_STARTING','RUNTIME_ERROR','BUILD_ERROR'): break
    time.sleep(10)
"
```
Expected: reaches `RUNNING`. If `BUILD_ERROR`/`RUNTIME_ERROR`, open the Space logs (`https://huggingface.co/spaces/$HF_USER/fraudguard-api?logs=build`) and fix — likely an artifact path or LFS issue in Task 2.

- [ ] **Step 3: Verify live `/health`**

Run:
```bash
BASE="https://$HF_USER-fraudguard-api.hf.space"
for i in $(seq 1 30); do curl -sf "$BASE/health" >/dev/null && break; sleep 5; done
curl -s "$BASE/health"
```
Expected: the same health JSON as Task 3 (allow ~30 s cold-start on first hit).

- [ ] **Step 4: Verify live `/score` (both presets)**

Run the same two `POST /score` calls from Task 3 Step 3 against `$BASE`.
Expected: fraud-like ≈ **0.989**, benign ≈ **0.000008** — matching the local run and `_demo()`.

- [ ] **Step 5: Record the milestone**

No source commit is required (the Space repo is separate). Ask the user before appending to `docs/notes.md` (project convention). Report the live URL and the two verified scores.

---

## Self-Review

**Spec coverage:**
- API Space reuses Dockerfile + `app_port: 8000` → Task 1 (README metadata) + Global Constraints. ✓
- Artifacts committed via LFS → Task 2 (`git lfs track`, copies) + Global Constraints. ✓
- `deploy/` dir with README template + re-runnable sync script (no hardcoded secrets/username) → Tasks 1, 2. ✓
- Pre-push local verification (build + curl) → Task 3. ✓
- HF token prerequisite gated at the exact step → Task 4 Step 1. ✓
- Post-push build-poll + live URL verification → Task 5. ✓
- Produces the 7.2 input URL → Task 5 Interfaces. ✓
- Dashboard (7.2) correctly out of scope → sync script stubs it (Task 2), separate plan. ✓

**Placeholder scan:** `<user>`/`$HF_USER` are legitimate runtime values (the constraint forbids hardcoding them), documented as user-provided in Task 4. Preset field values carry an explicit fallback to `_demo()`'s exact inputs. No TBD/TODO. ✓

**Type/name consistency:** `sync_spaces.sh <api|dashboard> <space-git-url>` signature is identical across Tasks 2 and 5; Space repo id `$HF_USER/fraudguard-api` and public host `$HF_USER-fraudguard-api.hf.space` used consistently in Tasks 4–5. ✓
