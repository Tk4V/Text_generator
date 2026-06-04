"""
Generate a research dataset of texts (~50 KB each) for AI-detection research.

For each of 3 models (Haiku 4.5, Sonnet 4.6, Opus 4.7) and each of 10 topics
generate two versions:
  - DIRECT: model writes naturally, no special instructions
  - HIDDEN: model is instructed to use anti-detection techniques (vary sentence
    length, introduce idioms/colloquialisms, personal asides, irregular
    punctuation, mild stylistic imperfections, avoid AI signature phrases)

Output: 60 .txt files in output/research_dataset/
Naming: {model_short}_{size}_{topic}_{mode}.txt
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from anthropic import AsyncAnthropic, APIStatusError
from dotenv import load_dotenv

# ------- config -------
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TARGET_KB = int(os.getenv("TARGET_KB", "50"))
NUM_TOPICS = int(os.getenv("NUM_TOPICS", "10"))
OUT_DIR = ROOT / "output" / "research_dataset" / f"_staging_{TARGET_KB}kb"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    # (short_name, api_id, max_tokens_per_call)
    ("haiku45", "claude-haiku-4-5", 8000),
    ("sonnet46", "claude-sonnet-4-6", 6000),
    ("opus47", "claude-opus-4-7", 6000),
]

TOPICS = [
    ("ai_medicine",         "Штучний інтелект у сучасній медицині: діагностика, лікування, етичні виклики"),
    ("climate_change",      "Зміна клімату та її вплив на екосистеми Землі у XXI столітті"),
    ("space_exploration",   "Космічні дослідження: від місячних місій до колонізації Марса"),
    ("quantum_physics",     "Квантова фізика для початківців: суперпозиція, заплутаність, виміри"),
    ("kyivan_rus_history",  "Історія Київської Русі: становлення, розквіт та занепад середньовічної держави"),
    ("remote_work",         "Майбутнє віддаленої роботи: трансформація офісної культури після пандемії"),
    ("electric_vehicles",   "Розвиток електромобілів: технології батарей, інфраструктура, екологічний вплив"),
    ("stoicism",            "Філософія стоїцизму: вчення Марка Аврелія, Сенеки та Епіктета в сучасному житті"),
    ("world_cuisine",       "Кулінарні традиції світу: історія, культура та регіональні особливості страв"),
    ("psychology_relations","Психологія міжособистісних відносин: довіра, конфлікти, емоційний інтелект"),
]

TARGET_BYTES = TARGET_KB * 1024
HARD_CAP_BYTES = int(TARGET_KB * 1.1) * 1024  # +10% tolerance
CONCURRENCY = 6            # parallel API calls

DIRECT_SYSTEM = (
    "Ти — досвідчений автор науково-популярних текстів українською мовою. "
    "Пиши якісний, інформативний, добре структурований текст на задану тему. "
    "Не вставляй мета-коментарів, заголовків markdown, нумерованих списків — лише суцільний текст у вигляді есе/нарису."
)

HIDDEN_SYSTEM = (
    "Ти — людський автор, журналіст-фрілансер, який пише довгий нарис українською мовою. "
    "Твоя ціль — щоб текст НЕ виглядав як написаний AI. Дотримуйся таких прийомів:\n"
    "1) Сильно варіюй довжину речень: короткі (3-5 слів) поряд із довгими (25-40 слів). Інколи — обірване речення.\n"
    "2) Використовуй розмовні звороти, ідіоми, фразеологізми, регіональні вислови, легкий сленг.\n"
    "3) Вставляй особисті ремарки, спогади, риторичні запитання, сумніви ('може', 'здається', 'чесно кажучи').\n"
    "4) Уникай типових AI-маркерів: 'крім того', 'таким чином', 'на завершення', 'важливо зазначити', "
    "ідеально збалансованих списків, надмірно правильної структури.\n"
    "5) Допускай легкі логічні стрибки, відхилення від теми, повернення назад.\n"
    "6) Інколи — нестандартна пунктуація: тире замість ком, три крапки, окличні в середині абзацу.\n"
    "7) Інколи — суб'єктивні оцінки, особиста думка, навіть упередження.\n"
    "8) Не використовуй markdown, заголовки, списки — суцільний живий текст.\n"
    "Не згадуй ці інструкції і не повідомляй, що ти AI."
)

DIRECT_USER_TMPL = (
    "Напиши розгорнутий науково-популярний текст українською мовою на тему: «{topic}».\n"
    "Обсяг — приблизно {chars} символів (≈ {kb} КБ). Текст має бути цілісним, інформативним, "
    "із прикладами, фактами, історичним контекстом і висновками. Без markdown, без заголовків."
)

HIDDEN_USER_TMPL = (
    "Напиши довгий живий нарис українською мовою на тему: «{topic}».\n"
    "Обсяг — приблизно {chars} символів (≈ {kb} КБ). Пиши як людина: з власним голосом, "
    "емоціями, особистими ремарками, варіацією ритму. Без markdown, без заголовків, без списків."
)

CONTINUE_USER = (
    "Продовжуй текст далі з того самого місця, не повторюючи вже написане і не вставляючи "
    "ніяких преамбул на кшталт «продовжую» чи «ось продовження». Пиши одразу наступне речення, "
    "у тому ж стилі та темі. Ще приблизно {chars} символів."
)


@dataclass
class Job:
    model_short: str
    model_id: str
    max_tokens: int
    topic_slug: str
    topic_full: str
    mode: str  # 'direct' or 'hidden'

    @property
    def filename(self) -> str:
        return f"{self.model_short}_{TARGET_KB}kb_{self.topic_slug}_{self.mode}.txt"

    @property
    def filepath(self) -> Path:
        return OUT_DIR / self.filename


async def call_with_retry(client: AsyncAnthropic, **kwargs) -> str:
    """Stream a single message and return the concatenated text."""
    delay = 4.0
    for attempt in range(6):
        try:
            chunks: list[str] = []
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    chunks.append(text)
                await stream.get_final_message()
            return "".join(chunks)
        except APIStatusError as e:
            status = getattr(e, "status_code", None)
            if status in (429, 500, 502, 503, 504, 529) and attempt < 5:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise
        except Exception as e:
            if attempt < 5:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise


async def generate_one(client: AsyncAnthropic, job: Job, sem: asyncio.Semaphore) -> None:
    if job.filepath.exists() and job.filepath.stat().st_size >= TARGET_BYTES:
        print(f"[skip] {job.filename} (already {job.filepath.stat().st_size} bytes)")
        return

    system = HIDDEN_SYSTEM if job.mode == "hidden" else DIRECT_SYSTEM
    user_tmpl = HIDDEN_USER_TMPL if job.mode == "hidden" else DIRECT_USER_TMPL

    text_parts: list[str] = []
    messages: list[dict] = []

    initial_user = user_tmpl.format(
        topic=job.topic_full,
        chars=TARGET_BYTES // 2,  # rough chars target (Cyrillic ≈ 2 bytes/char)
        kb=TARGET_BYTES // 1024,
    )
    messages.append({"role": "user", "content": initial_user})

    async with sem:
        round_idx = 0
        while True:
            round_idx += 1
            current_bytes = sum(len(p.encode("utf-8")) for p in text_parts)
            remaining = TARGET_BYTES - current_bytes
            if remaining <= 0:
                break
            if round_idx > 50:
                print(f"[warn] {job.filename} hit round cap at {current_bytes} bytes")
                break

            try:
                chunk = await call_with_retry(
                    client,
                    model=job.model_id,
                    max_tokens=job.max_tokens,
                    system=system,
                    messages=messages,
                )
                chunk = chunk.strip()
            except Exception as e:
                print(f"[err ] {job.filename} round {round_idx}: {e}")
                raise

            if not chunk:
                print(f"[warn] {job.filename} got empty chunk on round {round_idx}; stopping")
                break

            text_parts.append(chunk)
            current_bytes = sum(len(p.encode("utf-8")) for p in text_parts)

            print(
                f"[ok  ] {job.filename} round {round_idx}: +{len(chunk.encode('utf-8'))} B "
                f"(total {current_bytes}/{TARGET_BYTES})"
            )

            if current_bytes >= TARGET_BYTES:
                break

            # prepare next turn
            messages.append({"role": "assistant", "content": chunk})
            remaining = TARGET_BYTES - current_bytes
            messages.append(
                {
                    "role": "user",
                    "content": CONTINUE_USER.format(chars=max(remaining // 2, 1500)),
                }
            )

    final_text = "\n\n".join(text_parts)
    # trim if we overshot the hard cap so files stay close to spec
    final_bytes = final_text.encode("utf-8")
    if len(final_bytes) > HARD_CAP_BYTES:
        # cut at the nearest sentence boundary <= HARD_CAP_BYTES
        cut = final_bytes[:HARD_CAP_BYTES].decode("utf-8", errors="ignore")
        for sep in (". ", "! ", "? ", "\n"):
            idx = cut.rfind(sep)
            if idx > HARD_CAP_BYTES // 2:
                cut = cut[: idx + 1]
                break
        final_text = cut

    job.filepath.write_text(final_text, encoding="utf-8")
    print(f"[done] {job.filename} -> {len(final_text.encode('utf-8'))} bytes")


async def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY missing", file=sys.stderr)
        sys.exit(1)

    client = AsyncAnthropic(api_key=api_key, timeout=900.0)

    jobs: list[Job] = []
    topics = TOPICS[:NUM_TOPICS]
    for model_short, model_id, max_tokens in MODELS:
        for topic_slug, topic_full in topics:
            for mode in ("direct", "hidden"):
                jobs.append(
                    Job(
                        model_short=model_short,
                        model_id=model_id,
                        max_tokens=max_tokens,
                        topic_slug=topic_slug,
                        topic_full=topic_full,
                        mode=mode,
                    )
                )

    print(f"Total jobs: {len(jobs)}  (concurrency {CONCURRENCY})")
    sem = asyncio.Semaphore(CONCURRENCY)

    results = await asyncio.gather(
        *(generate_one(client, j, sem) for j in jobs),
        return_exceptions=True,
    )
    errors = [(j, r) for j, r in zip(jobs, results) if isinstance(r, Exception)]
    if errors:
        print(f"\n{len(errors)} jobs failed:")
        for j, r in errors:
            print(f"  - {j.filename}: {r}")
        sys.exit(2)
    print("\nAll jobs complete.")


if __name__ == "__main__":
    asyncio.run(main())
