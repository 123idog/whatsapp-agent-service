#!/usr/bin/env bash
# Deploy to Google Cloud Run. Safe to re-run: existing resources are reused.
#
#   PROJECT_ID=my-project ./deploy/cloud_run.sh
#
# Needs: an authenticated gcloud, billing on the project, and a DATABASE_URL secret holding a
# DIRECT Postgres connection string (not a transaction pooler: advisory locks are per session).
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-asia-southeast1}"
SERVICE="${SERVICE:-whatsapp-agent-service}"
RUNTIME_SA="agent-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
BUILD_SA="agent-build@${PROJECT_ID}.iam.gserviceaccount.com"

cd "$(dirname "$0")/.."
gc() { gcloud --project "$PROJECT_ID" --quiet "$@"; }

gc services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com

gc secrets describe DATABASE_URL >/dev/null # fails early if it was never created
if ! gc secrets describe API_KEY >/dev/null 2>&1; then
  # Generated straight into Secret Manager; never printed or written to disk.
  openssl rand -hex 32 | tr -d '\r\n' | gc secrets create API_KEY \
    --replication-policy=automatic --data-file=-
fi

# Two identities: the running service can only read its two secrets; only the build can build.
for sa in agent-runtime agent-build; do
  gc iam service-accounts describe "${sa}@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 ||
    gc iam service-accounts create "$sa"
done
for secret in DATABASE_URL API_KEY; do
  gc secrets add-iam-policy-binding "$secret" --member="serviceAccount:${RUNTIME_SA}" \
    --role=roles/secretmanager.secretAccessor >/dev/null
done
gc projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${BUILD_SA}" \
  --role=roles/run.builder --condition=None >/dev/null

# --no-cpu-throttling: the webhook answers first and works in the background; by default Cloud
#   Run takes the CPU away once the response is sent.
# --concurrency 8 stays below the store's pool size (10 connections).
# --allow-unauthenticated: Meta cannot send Google credentials; the app enforces its own auth.
gc run deploy "$SERVICE" --source . --region "$REGION" \
  --service-account "$RUNTIME_SA" \
  --build-service-account "projects/${PROJECT_ID}/serviceAccounts/${BUILD_SA}" \
  --set-secrets "DATABASE_URL=DATABASE_URL:latest,API_KEY=API_KEY:latest" \
  --min-instances 0 --max-instances 1 --concurrency 8 --cpu 1 --memory 512Mi \
  --no-cpu-throttling --allow-unauthenticated

URL="$(gc run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
curl -fsS "${URL}/health"
echo
echo "Deployed: ${URL}"
