# Developing Soft Skills — Book Generator

Hierarchical multi-agent pipeline (Claude Agent SDK) that generates a
500-page non-fiction book on soft skills, delivered as a clean plain
`.txt` file (`output/final.txt`).

## Architecture

Planning → Drafting → Reflection → Humanization → Detector loop → Assembly.

Per-agent model routing lives in `config.yaml`. See `BUILD_AND_RUN-2.md` for
the full spec; this README is the operator handbook.

```
softskills-book-pipeline/
├── main.py                    # CLI entry point
├── config.yaml                # pipeline parameters + model routing
├── book_outline.yaml          # fixed 30-chapter outline
├── forbidden_phrases.txt      # AI-tell phrase blacklist (seed)
├── orchestrator/              # EditorInChief, state machine, assembler
├── agents/                    # 17 specialised agents
├── detectors/                 # Binoculars, Fast-DetectGPT, GLTR
├── storage/                   # SQLite continuity DB, factsheets, anchors
├── output/                    # drafts, final.txt, reports
├── logs/                      # JSONL per-agent + pipeline.log
└── scripts/                   # shell helpers
```

## Setup

```bash
# from project root
pip install -r requirements.txt
python -m spacy download en_core_web_lg
python -m nltk.downloader wordnet punkt averaged_perceptron_tagger

cp .env.example .env
# edit .env, set ANTHROPIC_API_KEY=sk-ant-...

# initialise SQLite
python main.py init-db

# (optional) download detector backbones — ~15 GB
python scripts/download_detector_models.py
```

## Smoke test (one chapter)

```bash
bash scripts/run_test_mode.sh
# verify
file output/final.txt          # → UTF-8 Unicode text
head -50 output/final.txt
grep -c '^#\|\*\*\|^- ' output/final.txt   # → 0 (no Markdown)
```

## Full run

```bash
tmux new -s softskills-book
bash scripts/run_full_pipeline.sh
# Ctrl+B then D to detach; tmux attach -t softskills-book to reattach
```

Re-running picks up where it left off — pipeline state is checkpointed to
`output/pipeline_state.json` after every stage, and every per-chapter
artifact is idempotent on disk.

## Useful commands

```bash
python main.py status                 # print pipeline state
python main.py run --stage drafting   # resume from a specific stage
python main.py run --chapter 1        # single chapter end-to-end
python main.py assemble               # rebuild final.txt only
bash scripts/benchmark_detector.sh --input output/final.txt
```

## Dynamic text size and chapter count

You can override the outline's hard-coded "30 chapters × 5000 words" via CLI
flags — no need to edit `book_outline.yaml` or `config.yaml`:

| Flag | Effect |
| --- | --- |
| `--chapters N` | Use exactly `N` chapters. If `N` is smaller than the outline, it is trimmed. If larger, generic chapters are appended. |
| `--words-per-chapter W` | Set the per-chapter target to `W` words for every chapter. |
| `--total-words T` | Set the global target. If `--words-per-chapter` is not provided, `T` is split evenly across chapters. |

Examples:

```bash
# Short book: 10 chapters of 3000 words each (≈ 30k words)
python main.py run --chapters 10 --words-per-chapter 3000

# Custom total budget, auto-distributed
python main.py run --chapters 15 --total-words 60000

# Same flags work with assemble / status / init-db, so the override
# stays consistent across resume cycles:
python main.py run --chapters 10 --words-per-chapter 3000
python main.py status --chapters 10 --words-per-chapter 3000
python main.py assemble --chapters 10 --words-per-chapter 3000
```

> **Note** — overrides are applied in memory each run; the source
> `book_outline.yaml` is never modified. Pass the same flags whenever
> you resume so the pipeline keeps a consistent view of chapter count
> and length.

## Outputs

```
output/
├── final.txt                 # 500-page book, plain text — DELIVERABLE
├── final_with_metadata.md    # internal Markdown view (debug)
├── report.json               # detector scores, per-chapter status
├── drafts/                   # per-chapter sections + outlines
└── pipeline_state.json       # resumable checkpoint
```

## Troubleshooting

- **Markdown leaked into `final.txt`** — run `bash scripts/convert_to_txt.sh`.
- **Detector loop won't pass a chapter** — see `output/problem_chapters.json`,
  rerun with `bash scripts/run_single_chapter.sh --chapter N --aggression max`.
- **Crashed mid-run** — just rerun the same command; resumes from the last
  saved stage.
- **Citations look suspicious** — check `storage/factsheets/chapter_N.json`
  for the `verified: false` flag and replace manually.

## Notes

- Anthropic prompt caching is enabled on stable context (outline, style
  profile, bibles) — ~90% input-cost reduction.
- All API calls log to `logs/<agent>.jsonl` plus a combined `logs/pipeline.log`.
- The detector backbones are loaded lazily; when the weights are not
  installed, detectors fall back to deterministic statistical proxies so
  the pipeline still runs end-to-end (with weaker humanization signal).
