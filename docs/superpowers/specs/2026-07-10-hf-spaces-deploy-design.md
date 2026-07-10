# FraudGuard — Hugging Face Spaces deployment (design)

**Date:** 2026-07-10
**Status:** approved (brainstorming) → pending implementation plan
**Milestone(s):** 7.1 (API Space), 7.2 (Dashboard Space)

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

## Out of scope

- Probability calibration, centralising `FEATURE_COLUMNS`, the XGBoost
  importance printout bug (existing deferred debt).
- Custom domains, CI-driven auto-deploy on push, GHCR, MongoDB persistence
  (later roadmap).
