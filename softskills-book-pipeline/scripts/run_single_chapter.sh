#!/usr/bin/env bash
# Generate a single chapter end-to-end (planning + drafting + assembly).
# Usage: scripts/run_single_chapter.sh --chapter 1 [--aggression high|max]
set -euo pipefail
cd "$(dirname "$0")/.."

CHAPTER=1
AGGRESSION=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --chapter) CHAPTER="$2"; shift 2 ;;
    --aggression) AGGRESSION="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

python main.py run --chapter "$CHAPTER"
