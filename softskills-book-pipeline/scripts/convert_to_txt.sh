#!/usr/bin/env bash
# Re-run only the final assembler. Use if Markdown leaked into final.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py assemble
echo "---"
echo "Verification:"
file output/final.txt || true
wc -w output/final.txt || true
grep -c '^#\|\*\*\|^- ' output/final.txt || true
