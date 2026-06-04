"""Download the three detector backbones to the local HuggingFace cache.

Heavy: ~15 GB. Run once before invoking the detector loop.
"""
from __future__ import annotations

import sys

MODELS = [
    "tiiuae/falcon-7b",
    "tiiuae/falcon-7b-instruct",
    "EleutherAI/gpt-neo-2.7B",
    "gpt2-large",
]


def main() -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        print(f"transformers not installed: {exc}")
        return 1
    for name in MODELS:
        print(f"--- downloading {name} ---")
        try:
            AutoTokenizer.from_pretrained(name)
            AutoModelForCausalLM.from_pretrained(name)
        except Exception as exc:
            print(f"  failed: {exc}")
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
