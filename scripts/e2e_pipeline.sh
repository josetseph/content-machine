#!/usr/bin/env bash
# Full E2E pipeline test: whisper align → plan-characters → plan → images → assemble
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
PROJECT=projects/sample-benchmark
LOG="$PROJECT/e2e_pipeline.log"

exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) E2E pipeline start ==="

echo "--- Align (Whisper) ---"
content-machine align "$PROJECT" --force

echo "--- Plan style (LLM → style.yaml) ---"
content-machine plan-style "$PROJECT" --force

echo "--- Plan characters (LLM → project/characters/*.yaml) ---"
content-machine plan-characters "$PROJECT" --force

echo "--- Plan scenes ---"
content-machine plan-scenes "$PROJECT" --max-scenes 3 --force

echo "--- Plan frames + generate images ---"
content-machine plan-frames "$PROJECT" --force
content-machine generate-images "$PROJECT" --force

echo "--- Assemble video ---"
content-machine assemble "$PROJECT" --output "output.mp4"

echo "=== $(date) E2E pipeline complete ==="
ls -lh "$PROJECT"/output.mp4
