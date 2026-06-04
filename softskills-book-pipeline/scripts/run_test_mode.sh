#!/usr/bin/env bash
# Smoke test: one chapter through the pipeline, output to .txt.
set -euo pipefail
cd "$(dirname "$0")/.."

python main.py init-db
python main.py run --chapter 1
ls -la output/final.txt
head -40 output/final.txt
