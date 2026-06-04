#!/usr/bin/env bash
# Full end-to-end run. Resumable: re-running picks up from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
python main.py run 2>&1 | tee -a logs/run_full_pipeline.log
