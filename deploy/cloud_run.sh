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
# Every 5 minutes while the shop is open (Sun-Fri). Out of hours nobody could approve a draft,
# and a sweep around the clock would keep a scale-to-zero database awake all month.
SWEEP_SCHEDULE="${SWEEP_SCHEDULE:-*/5 8-18 * * 0-5}"
SWEEP_TIMEZONE="${SWEEP_TIMEZONE:-Asia/Jerusalem}"
# Set to 1 before connecting WhatsApp: the webhook answers first and works in the background,
# and without this Cloud Run takes the CPU away once the response is sent. It is billed for
# every second an instance is up, so with a 5-minute schedule it is close to a full-time bill.
CPU_ALWAYS_ON="${CPU_ALWAYS_ON:-0}"
RUNTIME_SA="agent-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
BUILD_SA="agent-build@${PROJECT_ID}.iam.gserviceaccount.com"
SCHEDULER_SA="agent-scheduler@${PROJECT_ID}.iam.gserviceaccount.com"

cd "$(dirname "$0")/.."
gc() { gcloud --project "$PROJECT_ID" --quiet "$@"; }

gc services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com cloudscheduler.googleapis.com

gc secrets describe DATABASE_URL >/dev/null # fails early if it was never created
if ! gc secrets describe API_KEY >/dev/null 2>&1; then
  # Generated straight into Secret Manager; never printed or written to disk.
  openssl rand -hex 32 | tr -d '\r\n' | gc secrets create API_KEY \
    --replication-policy=automatic --data-file=-
fi

# Three identities: the running service can only read its two secrets, only the build can
# build, and the scheduler has no permissions at all: the app recognises it by its token.
for sa in agent-runtime agent-build agent-scheduler; do
  gc iam service-accounts describe "${sa}@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 ||
    gc iam service-accounts create "$sa"
done
for secret in DATABASE_URL API_KEY; do
  gc secrets add-iam-policy-binding "$secret" --member="serviceAccount:${RUNTIME_SA}" \
    --role=roles/secretmanager.secretAccessor >/dev/null
done
gc projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${BUILD_SA}" \
  --role=roles/run.builder --condition=None >/dev/null

cpu_flag=--cpu-throttling
if [ "$CPU_ALWAYS_ON" = 1 ]; then cpu_flag=--no-cpu-throttling; fi
# This form of the URL is known before the first deploy.
PROJECT_NUMBER="$(gc projects describe "$PROJECT_ID" --format='value(projectNumber)' | tr -d '\r')"
AUDIENCE="https://${SERVICE}-${PROJECT_NUMBER}.${REGION}.run.app"

# --concurrency 8 stays below the store's pool size (10 connections).
# --allow-unauthenticated: Meta cannot send Google credentials; the app enforces its own auth.
gc run deploy "$SERVICE" --source . --region "$REGION" \
  --service-account "$RUNTIME_SA" \
  --build-service-account "projects/${PROJECT_ID}/serviceAccounts/${BUILD_SA}" \
  --set-secrets "DATABASE_URL=DATABASE_URL:latest,API_KEY=API_KEY:latest" \
  --min-instances 0 --max-instances 1 --concurrency 8 --cpu 1 --memory 512Mi \
  --update-env-vars "FOLLOWUPS_ENABLED=1,SWEEP_INVOKER=${SCHEDULER_SA},SWEEP_AUDIENCE=${AUDIENCE}" \
  "$cpu_flag" --allow-unauthenticated

URL="$(gc run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
curl -fsS "${URL}/health"
echo

# No retries: the next run is five minutes away and looks at everyone again.
job=followup-sweep
verb=create
if gc scheduler jobs describe "$job" --location "$REGION" >/dev/null 2>&1; then verb=update; fi
gc scheduler jobs "$verb" http "$job" --location "$REGION" \
  --schedule "$SWEEP_SCHEDULE" --time-zone "$SWEEP_TIMEZONE" \
  --uri "${AUDIENCE}/v1/followups/sweep" --http-method POST \
  --oidc-service-account-email "$SCHEDULER_SA" --oidc-token-audience "$AUDIENCE" \
  --attempt-deadline 180s --max-retry-attempts 0 >/dev/null
echo "Deployed: ${URL}"
