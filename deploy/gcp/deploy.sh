#!/usr/bin/env bash
# Deploy the FraudGuard scoring API to Google Cloud Run from source.
#
# Cloud Run builds the repo Dockerfile via Cloud Build (upload filtered by
# ../../.gcloudignore, which whitelists the 4 gitignored model artifacts) and
# serves the container. Scales to zero when idle, so a low-traffic demo stays
# within the always-free tier.
#
# Prereqs (one-time, done by you):
#   gcloud auth login
#   gcloud config set project <PROJECT_ID>      # a project with billing enabled
#
# Usage:
#   deploy/gcp/deploy.sh <PROJECT_ID> [REGION]   # REGION defaults to us-central1
set -euo pipefail

PROJECT="${1:?usage: deploy.sh <gcp-project-id> [region]}"
REGION="${2:-us-central1}"
SERVICE="fraudguard-api"

REPO_ROOT="$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)"
cd "$REPO_ROOT"

echo ">> enabling required APIs (idempotent)"
gcloud services enable \
  run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project "$PROJECT"

echo ">> deploying $SERVICE to Cloud Run ($REGION)"
# --port 8000     : the container listens on 8000 (unchanged from the verified image)
# --memory 2Gi    : peak RSS ~700 MB (model graph) + per-request graph copy
# --concurrency 1 : each request allocates a full graph copy; keep memory bounded
# --min-instances 0 : scale to zero => $0 when idle
gcloud run deploy "$SERVICE" \
  --project "$PROJECT" \
  --region "$REGION" \
  --source . \
  --port 8000 \
  --memory 2Gi \
  --cpu 1 \
  --timeout 300 \
  --concurrency 1 \
  --min-instances 0 \
  --max-instances 2 \
  --allow-unauthenticated \
  --quiet

echo ">> deployed. Service URL:"
gcloud run services describe "$SERVICE" \
  --project "$PROJECT" --region "$REGION" --format 'value(status.url)'
