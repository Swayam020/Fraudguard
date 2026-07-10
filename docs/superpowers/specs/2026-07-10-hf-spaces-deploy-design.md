# FraudGuard — Hugging Face Spaces deployment (design)

**Date:** 2026-07-10
**Status:** approved (brainstorming) → **API host superseded, see Addendum below**
**Milestone(s):** 7.1 (API deploy), 7.2 (Dashboard deploy)

> **Addendum (2026-07-10) — API host pivoted HF Docker Space → Google Cloud Run.**
> During execution, `create_repo(space_sdk="docker")` returned **402 Payment
> Required**: Hugging Face no longer hosts Docker (or Gradio) Spaces on the free
> tier — it now requires PRO (~$9/mo). The torch+graph API is inherently a
> Docker service, so the "free HF Space" assumption is void. User chose
> **Google Cloud Run** (Docker-native, scale-to-zero, free tier covers demo
> traffic). See the "Cloud Run addendum" at the end of this doc for the revised
> API design; the HF-Space-specific artifacts (`deploy/hf-api/`,
> `sync_spaces.sh`) were removed. The Streamlit dashboard host (7.2) is
> re-decided when 7.2 is planned.

## Goal

Make FraudGuard a publicly reachable live demo: the FastAPI scoring service and
the Streamlit dashboard, both hosted, one shareable UI link. This closes the
"deploy" thread on the roadmap.

## Why Hugging Face Spaces (not Render)

The roadmap named "Render deploy", but a measured constraint changed the target:

- `FraudScorer` loads the graph + checkpoint + account maps at startup with a
  measured **peak RSS ~692 MB** (measured 2026-07-10 on the local cu118 torch;
  a CPU-only wheel trims torch but the graph/parquet tensors dominate and do not
  shrink). Load time ~4.4 s.
- Render's **free** and **$7 Starter** tiers are both **512 MB RAM** → the API
  OOMs on boot. Fitting a torch+graph service under 512 MB is not reliably
  achievable. Render Standard (2 GB) is ~$25/mo.
- **Hugging Face Spaces** free CPU basic gives **16 GB RAM**, is Docker-native,
  and is where ML reviewers already look. Chosen for both services.

## Architecture — two Spaces, one HF account

### 1. `fraudguard-api` — Docker Space
- Reuses the existing repo `Dockerfile` and `requirements-serving.txt`.
- HF Docker Spaces require the app to listen on a declared port. Set
  `app_port: 8000` in the Space `README.md` YAML front-matter → **no port code
  change**; the existing `CMD ... --port 8000` and `EXPOSE 8000` are correct.
- The Dockerfile COPYs 4 gitignored model artifacts (~35 MB total) from build
  context:
  - `data/processed/graph/hetero_data.pt` (22 MB)
  - `data/processed/graph/hetero_gat_best.pt` (220 KB)
  - `data/processed/graph/account_id_map.parquet` (3.6 MB)
  - `data/processed/paysim_200k_features.parquet` (9.3 MB)
  On a Space the build context is the Space's own git repo, so these must be
  committed **into the Space repo via Git LFS** (`*.pt`, `*.parquet`; two files
  exceed HF's 10 MB LFS recommendation).
- Public surface: `GET /health`, `POST /score`, `/docs` (Swagger).
- Cold start: free Spaces sleep after inactivity; wake ~30 s while the scorer
  loads. Documented in the Space README.

### 2. `fraudguard-dashboard` — Streamlit Space
- Native `sdk: streamlit` Space (no Docker): `app.py` + a small
  `requirements.txt` (streamlit, httpx) + README YAML metadata. HF runs
  `streamlit run` automatically.
- `FRAUDGUARD_API_URL` set as a Space **variable** →
  `https://<hf-user>-fraudguard-api.hf.space`. `dashboard/app.py` already reads
  `os.environ.get("FRAUDGUARD_API_URL", "http://localhost:8000")` → **no
  dashboard code change**.

## Populating the Spaces — `deploy/` sync approach

The model artifacts are gitignored in the main repo and each Space is a separate
git repo, so the Spaces cannot simply be a `git push` of the main repo. Add a
`deploy/` directory to the main repo:

- `deploy/hf-api/README.md` — HF YAML metadata template for the API Space
  (`title`, `emoji`, `colorFrom/To`, `sdk: docker`, `app_port: 8000`, plus a
  short human description incl. the cold-start note).
- `deploy/hf-dashboard/README.md` — HF metadata for the dashboard Space
  (`sdk: streamlit`, `app_file`, note that `FRAUDGUARD_API_URL` is set as a
  Space variable).
- `deploy/hf-dashboard/requirements.txt` — streamlit + httpx pins for the
  Streamlit Space runtime.
- `deploy/sync_spaces.sh` — reproducible, **re-runnable** script that, per
  Space, assembles a clean working tree (copies the needed code + artifacts,
  drops in the README, initialises Git LFS tracking for `*.pt`/`*.parquet`) and
  pushes to the Space git remote. Takes the HF username / Space URLs as
  arguments or env vars; does not hardcode secrets.

Rationale: keeps the main repo clean, makes redeploys one command, and documents
the deployment end-to-end.

## Milestones (one per turn, per project rhythm)

- **7.1 — API Space live.** `deploy/hf-api/`, sync-script API path, LFS, Space
  created, pushed, build green, verified `GET /health` + `POST /score` against
  the public `*.hf.space` URL (fraud-like preset ≈ 0.989, benign ≈ 0.000008,
  matching `inference.py` `_demo()`).
- **7.2 — Dashboard Space live.** `deploy/hf-dashboard/`, sync-script dashboard
  path, Space created with `FRAUDGUARD_API_URL` variable pointing at the 7.1 API
  URL, build green, UI verified end-to-end (health sidebar green, a scored
  transaction round-trips through the live API).

## Verification strategy

- **Pre-push (local):** rebuild the API Docker image with the exact Space config
  and `curl` `/health` + `/score`; run the dashboard locally against the live
  API URL once 7.1 is up.
- **Post-push:** poll each Space's build logs to green, then hit the live URLs
  (curl for API, headless browser / AppTest-against-live for dashboard).
- Methodology principle unchanged: this milestone involves no model
  training/selection, so no validation/test discipline concern.

## Prerequisite (user-provided)

An HF account plus a **write token** (`huggingface-cli login`, or a token
supplied to the session). Needed to create the two Spaces and push. Flagged at
the exact step in the plan; no deploy action taken until it is available.

## Cloud Run addendum (revised API design — supersedes the API Space section)

The **same verified Docker image** is deployed to **Google Cloud Run** instead
of an HF Docker Space. Everything else (the Dockerfile, `requirements-serving.txt`,
the 4 model artifacts) is unchanged.

**Deploy artifacts (replace `deploy/hf-api/` + `sync_spaces.sh`):**
- `.gcloudignore` — controls the Cloud Build upload. Its presence makes gcloud
  ignore `.gitignore`, so it explicitly whitelists the 4 gitignored model
  artifacts and excludes everything heavy (raw CSV, venv, docs, tests). Verified
  with `gcloud meta list-files-for-upload`: 35 MB upload, 4 artifacts, no raw CSV.
- `deploy/gcp/deploy.sh <PROJECT_ID> [REGION]` — enables the required APIs
  (run, cloudbuild, artifactregistry) and runs `gcloud run deploy --source .`
  with the Cloud-Run-specific settings below.

**Cloud Run settings and why:**
- `--port 8000` — Cloud Run routes to the container's port 8000; the verified
  image is unchanged (no `$PORT` edit needed).
- `--memory 2Gi` — measured peak RSS ~700 MB for the model graph, plus each
  request allocates a fresh graph copy during the forward pass.
- `--concurrency 1` — `score()` is read-only on `self.data` (builds a fresh
  `aug` graph via `torch.cat`), so it is concurrency-safe; concurrency is capped
  at 1 anyway to bound per-request memory at 2Gi.
- `--min-instances 0` — scale to zero → $0 when idle; ~15 s cold start while the
  model loads (matches the local ~12 s startup).
- `--allow-unauthenticated` — public demo endpoint.

**Prerequisite (user-provided):** a GCP project with **billing enabled**, and
`gcloud auth login` + `gcloud config set project <id>`. Cloud Build /
Artifact Registry / Cloud Run require billing even though demo traffic stays in
the free tier.

**Verification (revised Task 5):** run `deploy/gcp/deploy.sh`, capture the
`*.run.app` URL, then curl live `/health` (val PR-AUC 0.5127) and both `/score`
presets (fraud-like ≈ 0.989, benign ≈ 0.000008).

## Out of scope

- Probability calibration, centralising `FEATURE_COLUMNS`, the XGBoost
  importance printout bug (existing deferred debt).
- Custom domains, CI-driven auto-deploy on push, GHCR, MongoDB persistence
  (later roadmap).
