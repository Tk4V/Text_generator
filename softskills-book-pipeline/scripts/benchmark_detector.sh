#!/usr/bin/env bash
# Score a text file with all 3 detectors. Prints JSON with the mean AI score.
set -euo pipefail
cd "$(dirname "$0")/.."

INPUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "$INPUT" ]]; then
  echo "usage: scripts/benchmark_detector.sh --input output/final.txt"
  exit 1
fi

python - <<PY
import json
from pathlib import Path
from detectors import run_all_detectors

text = Path("$INPUT").read_text(encoding="utf-8")
score = run_all_detectors(text)
print(json.dumps(score.to_dict(), indent=2))
PY
