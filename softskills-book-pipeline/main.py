"""CLI entry point for the soft-skills book pipeline.

Examples:
    python main.py run                       # full pipeline
    python main.py run --stage planning      # only run planning
    python main.py run --stage drafting
    python main.py run --chapter 1           # single-chapter end-to-end (test mode)
    python main.py run --chapters 10 --words-per-chapter 3000
    python main.py run --total-words 50000   # auto-distribute across chapters
    python main.py assemble                  # re-run final assembler only
    python main.py status                    # show pipeline state
    python main.py init-db                   # initialize SQLite schema
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running as a script from project root
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator.editor_in_chief import EditorInChief
from orchestrator.pipeline_state import Stage
from storage.db import init_db


load_dotenv()


def _editor(args: argparse.Namespace) -> EditorInChief:
    return EditorInChief(
        config_path=args.config,
        chapters_override=getattr(args, "chapters", None),
        words_per_chapter_override=getattr(args, "words_per_chapter", None),
        total_words_override=getattr(args, "total_words", None),
    )


async def cmd_run(args: argparse.Namespace) -> int:
    editor = _editor(args)
    if args.chapter is not None:
        cid = int(args.chapter)
        spec = next(c for c in editor.outline["chapters"] if c["id"] == cid)
        await editor.run_planning()
        await editor._draft_chapter(spec, prev_summary="")
        # Skip heavy stages for single-chapter smoke test; just assemble it
        editor.run_assembly()
        return 0
    if args.stage:
        stage = Stage(args.stage.upper())
        editor.state.stage = stage
        editor.store.save(editor.state)
    await editor.run()
    return 0


async def cmd_assemble(args: argparse.Namespace) -> int:
    editor = _editor(args)
    editor.run_assembly()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    editor = _editor(args)
    print(json.dumps(editor.state.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_init_db(args: argparse.Namespace) -> int:
    editor = _editor(args)
    init_db(editor.db_path)
    print(f"initialized {editor.db_path}")
    return 0


def _add_size_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--chapters",
        type=int,
        help="override the number of chapters (trims or extends the outline)",
    )
    p.add_argument(
        "--words-per-chapter",
        type=int,
        help="override target words per chapter",
    )
    p.add_argument(
        "--total-words",
        type=int,
        help="override total target word count (auto-distributes across chapters)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="softskills-book")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="run the pipeline (resumable)")
    run_p.add_argument(
        "--stage",
        choices=[s.value.lower() for s in Stage],
        help="force the pipeline to start at this stage",
    )
    run_p.add_argument("--chapter", type=int, help="single-chapter smoke test")
    _add_size_args(run_p)

    assemble_p = sub.add_parser("assemble", help="rerun the final assembler only")
    _add_size_args(assemble_p)
    status_p = sub.add_parser("status", help="print pipeline state")
    _add_size_args(status_p)
    init_p = sub.add_parser("init-db", help="initialize SQLite schema")
    _add_size_args(init_p)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return asyncio.run(cmd_run(args))
    if args.cmd == "assemble":
        return asyncio.run(cmd_assemble(args))
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "init-db":
        return cmd_init_db(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
