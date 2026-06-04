# AI Long-Form Text Generator — Build & Run Instructions

This Markdown file is the **instruction manual for Claude Code**. The application it describes will generate a **500-page non-fiction book on soft skills, delivered as a plain `.txt` file**.

Read this entire file before starting. Execute in order.

---

## Book Project Details (fixed)

**Title:** *Developing Soft Skills: A Practical Methodology for Better Communication*

**Note on the title:** the user's original phrasing ("Methodics of improving soft skills and communication between people") has grammatical issues — "methodics" is not standard English, and "between people" is redundant with "interpersonal." The corrected, publication-ready title above preserves the original intent.

**Genre:** Non-fiction / self-development / professional development

**Audience:** Working professionals, team leads, students, anyone seeking to improve interpersonal effectiveness

**Theme description:**
> A comprehensive, evidence-based methodology for developing soft skills with a primary focus on interpersonal communication. The book combines psychological research, behavioral science, practical exercises, real-world case studies, and step-by-step protocols. It addresses active listening, empathy, conflict resolution, assertiveness, emotional intelligence, persuasion, nonverbal communication, cross-cultural communication, public speaking, written communication, feedback delivery, and difficult conversations. Each chapter follows the structure: theory → research evidence → practical methodology → exercises → case studies → common pitfalls → measurement of progress.

**Target length:** 150,000 words (~500 pages)

**Chapter count:** 30 chapters organized into 5 parts:
1. **Foundations** (Self-Awareness, Emotional Intelligence basics) — 5 chapters
2. **Core Communication Skills** (Listening, Speaking, Nonverbal) — 7 chapters
3. **Advanced Interpersonal Skills** (Empathy, Persuasion, Influence) — 6 chapters
4. **Difficult Situations** (Conflict, Feedback, Tough Conversations) — 6 chapters
5. **Application Contexts** (Workplace, Cross-Cultural, Digital, Leadership) — 6 chapters

**Output format:**
- **Final book deliverable:** `output/final.txt` (plain text, UTF-8)
- **Intermediate drafts:** Markdown (used internally by the pipeline for structured editing)
- **Reports / logs / config:** JSON / YAML

The `.txt` final must be clean: chapter headings as plain text, no Markdown syntax, no asterisks, no hashes. Use ALL CAPS for part headings and Title Case for chapter headings, separated by blank lines.

---

# PHASE 1 — BUILD THE APPLICATION

## Project Goal

Build a CLI Python application using the **Anthropic Claude Agent SDK** that generates the non-fiction book defined above, with reduced detectability by AI-text detectors (Binoculars, Fast-DetectGPT, RADAR, GPTZero).

Architecture: hierarchical multi-agent pipeline with reflection loops, adversarial paraphrasing, and stylometric humanization.

**Non-fiction adaptation:** Several agents from the original novel-writing architecture are repurposed:
- `PlotArchitect` → **ChapterArchitect** (didactic structure: concept hierarchy, learning progression, dependencies between chapters)
- `CharacterBible` → **CaseStudyBible** (recurring example people across chapters — e.g., "Maria the team lead" appearing in chapters 4, 11, 18)
- `WorldBuilder` → **ContextBuilder** (recurring workplace/social settings used in examples)
- `DialogueSpecialist` → focused on example dialogues inside case studies
- `SceneWriter` → **SectionWriter** (writes book sections, not narrative scenes)
- New: **ExerciseWriter** (designs practical exercises at chapter ends)

Everything else stays the same.

## Tech Stack

- Python 3.11+
- `claude-agent-sdk` (latest)
- Models routed per agent (see table below)
- Storage: SQLite for case-study consistency, JSON for state, Markdown for intermediate drafts
- **Final output:** plain `.txt`
- Extra libs: `spacy` (en_core_web_lg), `nltk` (WordNet), `sentence-transformers`, `pandas`, `tqdm`, `python-dotenv`, `pyyaml`, `aiofiles`

## Model Routing Strategy

Each agent uses the cheapest model that delivers quality for its task. **Non-negotiable** for budget efficiency:

| Agent | Model | Reason |
|---|---|---|
| Orchestrator (Editor-in-Chief) | `claude-opus-4-7` | Master coordination — quality critical |
| ChapterArchitect | `claude-opus-4-7` | Pedagogical sequencing across 30 chapters |
| CaseStudyBible | `claude-sonnet-4-6` | Creates recurring example people |
| ContextBuilder | `claude-haiku-4-5-20251001` | Template-based scenario creation |
| StyleVoice | `claude-opus-4-7` | Voice consistency (warm/expert/practical) |
| ResearchAgent | `claude-sonnet-4-6` | Web tools for citing real research |
| SectionWriter | `claude-sonnet-4-6` | Matches Opus on prose, 40% cheaper |
| DialogueSpecialist | `claude-sonnet-4-6` | Example conversations in case studies |
| ExerciseWriter | `claude-sonnet-4-6` | Designs practical exercises |
| DescriptionWriter | `claude-haiku-4-5-20251001` | Scene-setting in case studies |
| ContinuityAuditor | `claude-opus-4-7` | Concept consistency across chapters |
| PacingCritic | `claude-haiku-4-5-20251001` | Information density per section |
| StyleAuditor | `claude-sonnet-4-6` | Style and pattern analysis |
| LogicChecker | `claude-sonnet-4-6` | Argumentative coherence |
| AdversarialParaphraser | `claude-sonnet-4-6` | High volume (15K+ calls) |
| StylometricMimic | `claude-opus-4-7` | Tonal subtlety |
| BurstinessInjector | `claude-haiku-4-5-20251001` | Mechanical rewriting |
| PerplexityShaper | `claude-haiku-4-5-20251001` | Word substitution |

Each agent's model is set in its class definition (`model = "..."`) and can be overridden via `config.yaml`.

## Project Structure

```
softskills-book-pipeline/
├── main.py                          # CLI entry point
├── config.yaml                      # generation parameters
├── book_outline.yaml                # fixed book theme and 30-chapter structure
├── .env                             # ANTHROPIC_API_KEY (optional)
├── requirements.txt
├── README.md
│
├── orchestrator/
│   ├── __init__.py
│   ├── editor_in_chief.py
│   ├── pipeline_state.py
│   └── final_assembler.py           # outputs plain .txt
│
├── agents/
│   ├── __init__.py
│   ├── base_agent.py
│   ├── planning/
│   │   ├── chapter_architect.py
│   │   ├── case_study_bible.py
│   │   ├── context_builder.py
│   │   ├── style_voice.py
│   │   └── research_agent.py
│   ├── writing/
│   │   ├── section_writer.py
│   │   ├── dialogue_specialist.py
│   │   ├── exercise_writer.py
│   │   └── description_writer.py
│   ├── reflection/
│   │   ├── continuity_auditor.py
│   │   ├── pacing_critic.py
│   │   ├── style_auditor.py
│   │   └── logic_checker.py
│   └── humanization/
│       ├── adversarial_paraphraser.py
│       ├── stylometric_mimic.py
│       ├── burstiness_injector.py
│       └── perplexity_shaper.py
│
├── detectors/
│   ├── binoculars_local.py
│   ├── fast_detectgpt.py
│   └── gltr_baseline.py
│
├── storage/
│   ├── schema.sql
│   ├── continuity.db                # populated at runtime
│   ├── used_ngrams.json
│   └── style_anchors/
│
├── output/
│   ├── drafts/                      # per-chapter Markdown drafts
│   ├── final.txt                    # FINAL DELIVERABLE — plain text
│   ├── final_with_metadata.md       # internal — for debugging
│   └── report.json
│
├── logs/
│
└── scripts/
    ├── run_full_pipeline.sh
    ├── run_single_chapter.sh
    ├── run_test_mode.sh             # 1-chapter smoke test
    ├── benchmark_detector.sh
    ├── convert_to_txt.sh            # md → clean txt converter
    └── download_detector_models.py
```

## Fixed Book Outline (`book_outline.yaml`)

This file is **created upfront and not modified** by the pipeline.

```yaml
book:
  title: "Developing Soft Skills: A Practical Methodology for Better Communication"
  target_word_count: 150000
  target_pages: 500
  format: "non-fiction methodology"

parts:
  - id: 1
    name: "Foundations"
    chapters: [1, 2, 3, 4, 5]
  - id: 2
    name: "Core Communication Skills"
    chapters: [6, 7, 8, 9, 10, 11, 12]
  - id: 3
    name: "Advanced Interpersonal Skills"
    chapters: [13, 14, 15, 16, 17, 18]
  - id: 4
    name: "Difficult Situations"
    chapters: [19, 20, 21, 22, 23, 24]
  - id: 5
    name: "Application Contexts"
    chapters: [25, 26, 27, 28, 29, 30]

chapters:
  - id: 1
    title: "Why Soft Skills Matter More Than Ever"
    target_words: 5000
    key_concepts: ["definition", "research evidence", "ROI of soft skills"]
  - id: 2
    title: "Self-Awareness as the Foundation"
    target_words: 5000
    key_concepts: ["self-assessment", "blind spots", "Johari window"]
  - id: 3
    title: "The Architecture of Emotional Intelligence"
    target_words: 5000
    key_concepts: ["four EI domains", "Goleman framework", "neuroscience basics"]
  - id: 4
    title: "Managing Your Emotional Responses"
    target_words: 5000
    key_concepts: ["amygdala hijack", "regulation strategies", "cognitive reappraisal"]
  - id: 5
    title: "Building a Growth Mindset for Soft Skills"
    target_words: 5000
    key_concepts: ["Dweck's research", "fixed vs growth", "deliberate practice"]
  - id: 6
    title: "The Foundations of Active Listening"
    target_words: 5000
    key_concepts: ["levels of listening", "barriers", "reflective listening"]
  - id: 7
    title: "Advanced Listening Techniques"
    target_words: 5000
    key_concepts: ["empathic listening", "paraphrasing", "silence as a tool"]
  - id: 8
    title: "Speaking Clearly and Concisely"
    target_words: 5000
    key_concepts: ["structure", "specificity", "removing filler"]
  - id: 9
    title: "The Art of Asking Questions"
    target_words: 5000
    key_concepts: ["open vs closed", "Socratic method", "probing questions"]
  - id: 10
    title: "Nonverbal Communication"
    target_words: 5000
    key_concepts: ["body language", "facial expressions", "proxemics"]
  - id: 11
    title: "Voice, Tone, and Vocal Delivery"
    target_words: 5000
    key_concepts: ["pitch", "pace", "emphasis", "pauses"]
  - id: 12
    title: "Public Speaking and Presentations"
    target_words: 5000
    key_concepts: ["structure", "audience analysis", "anxiety management"]
  - id: 13
    title: "Empathy in Practice"
    target_words: 5000
    key_concepts: ["cognitive vs affective empathy", "perspective taking"]
  - id: 14
    title: "Building Trust and Rapport"
    target_words: 5000
    key_concepts: ["consistency", "vulnerability", "reliability"]
  - id: 15
    title: "Persuasion and Influence"
    target_words: 5000
    key_concepts: ["Cialdini principles", "ethical persuasion", "framing"]
  - id: 16
    title: "Negotiation Fundamentals"
    target_words: 5000
    key_concepts: ["BATNA", "interests vs positions", "win-win"]
  - id: 17
    title: "Storytelling for Communication"
    target_words: 5000
    key_concepts: ["narrative structure", "emotional connection", "memorability"]
  - id: 18
    title: "Reading the Room"
    target_words: 5000
    key_concepts: ["group dynamics", "social cues", "atmosphere awareness"]
  - id: 19
    title: "Managing Conflict Productively"
    target_words: 5000
    key_concepts: ["conflict styles", "de-escalation", "common ground"]
  - id: 20
    title: "Giving Constructive Feedback"
    target_words: 5000
    key_concepts: ["SBI model", "specificity", "psychological safety"]
  - id: 21
    title: "Receiving Feedback Gracefully"
    target_words: 5000
    key_concepts: ["non-defensiveness", "clarification", "growth orientation"]
  - id: 22
    title: "Difficult Conversations"
    target_words: 5000
    key_concepts: ["preparation", "stakes acknowledgment", "outcomes focus"]
  - id: 23
    title: "Assertiveness Without Aggression"
    target_words: 5000
    key_concepts: ["DESC script", "boundaries", "saying no"]
  - id: 24
    title: "De-escalating Heated Moments"
    target_words: 5000
    key_concepts: ["physiological calming", "validation", "reframing"]
  - id: 25
    title: "Communication in the Workplace"
    target_words: 5000
    key_concepts: ["meetings", "1:1s", "stakeholder management"]
  - id: 26
    title: "Cross-Cultural Communication"
    target_words: 5000
    key_concepts: ["high vs low context", "Hofstede dimensions", "cultural humility"]
  - id: 27
    title: "Digital and Remote Communication"
    target_words: 5000
    key_concepts: ["written tone", "video calls", "asynchronous protocols"]
  - id: 28
    title: "Leadership Communication"
    target_words: 5000
    key_concepts: ["vision casting", "influence without authority", "delegation"]
  - id: 29
    title: "Communication in Personal Relationships"
    target_words: 5000
    key_concepts: ["intimacy", "repair attempts", "relational maintenance"]
  - id: 30
    title: "Building a Lifelong Practice"
    target_words: 5000
    key_concepts: ["habit formation", "feedback loops", "deliberate practice"]

chapter_template:
  required_sections:
    - hook                            # opening story or question
    - concept_introduction            # the idea explained
    - research_evidence               # studies, citations
    - methodology                     # step-by-step protocol
    - case_study                      # one extended real-feel example
    - exercises                       # 3-5 practical exercises
    - common_pitfalls                 # 5-7 mistakes people make
    - measurement                     # how to track progress
    - chapter_summary                 # 1-page wrap-up
```

## Detailed Agent Specifications

### Orchestrator (`orchestrator/editor_in_chief.py`)

Master coordinator. State machine: `PLANNING → DRAFTING → REFLECTION → HUMANIZATION → DETECTOR_LOOP → ASSEMBLY`. Holds global state in `pipeline_state.json`.

Tools:
- `dispatch_planning_phase()`
- `dispatch_section_writer(chapter_id, section_id)`
- `dispatch_reflection_round(chapter_id)`
- `dispatch_humanization(chapter_id)`
- `check_detector_score(text)`
- `finalize_chapter(chapter_id)`

### ChapterArchitect (`agents/planning/chapter_architect.py`)

Takes `book_outline.yaml` and expands each chapter into a section-by-section plan. Outputs `output/drafts/chapter_N_outline.json`:
```json
{
  "chapter_id": 1,
  "title": "Why Soft Skills Matter More Than Ever",
  "sections": [
    {"type": "hook", "target_words": 400, "content_brief": "Open with a manager's first-day mistake"},
    {"type": "concept_introduction", "target_words": 800, "content_brief": "..."}
  ],
  "case_study_assignments": ["maria_team_lead", "david_engineer"],
  "research_facts_needed": ["McKinsey 2024 soft skills study", "Harvard 2023 emotional intelligence ROI"]
}
```

### CaseStudyBible (`agents/planning/case_study_bible.py`)

Creates 15-20 recurring example people across chapters. SQLite schema:
```sql
CREATE TABLE case_study_people (
  id TEXT PRIMARY KEY,
  name TEXT,
  age INTEGER,
  occupation TEXT,
  personality_description TEXT,
  communication_style TEXT,
  recurring_challenge TEXT,
  speech_patterns TEXT,
  appears_in_chapters TEXT
);
```

Tool: `get_person_voice(person_id)` returns 5-10 sample sentences.

### ContextBuilder (`agents/planning/context_builder.py`)

Recurring settings (offices, meeting rooms, team dynamics). SQLite schema:
```sql
CREATE TABLE contexts (
  id TEXT PRIMARY KEY,
  name TEXT,
  description TEXT,
  team_dynamics TEXT,
  recurring_details TEXT,
  used_in_chapters TEXT
);
```

### StyleVoice (`agents/planning/style_voice.py`)

Outputs `style_profile.json`:
- voice_tone: "warm, expert, practical — avoiding both academic dryness and self-help cheerleading"
- sentence_length_mean, sentence_length_stdev
- vocabulary_register: "professional but accessible"
- punctuation_patterns
- forbidden_phrases (50 AI-typical phrases):
  - "delve into"
  - "it's important to note"
  - "furthermore"
  - "moreover"
  - "navigating the complexities"
  - "in today's fast-paced world"
  - "tapestry of"
  - "underscores the importance"
  - "leveraging synergies"
  - "in the realm of"
  - "ever-evolving landscape"
  - (50 total — list extended at build time)

### ResearchAgent (`agents/planning/research_agent.py`)

Tools: `web_search`, `web_fetch`. Generates one factsheet per chapter with **real, citable research**. Critical for non-fiction credibility. Stores in `storage/factsheets/chapter_N.json`.

**Important guardrails:** must verify research exists. Should not fabricate study citations. If unsure, flag in factsheet for human review. Each factsheet entry includes a `verified: true/false` field.

### SectionWriter (`agents/writing/section_writer.py`)

Main prose generator. Multiple instances run in parallel. Prompt template:
```
You are writing Section {N} of Chapter {M}: {section_type}.

CONTEXT YOU MUST RESPECT:
- Previous chapters summary: {summary}
- This section's role in chapter: {section_purpose}
- Key concepts to cover: {key_concepts}
- Connections to other chapters: {cross_references}

CASE STUDY PEOPLE TO USE: {person_voice_samples}
CONTEXT/SETTING: {context_details}
RESEARCH FACTS: {research_facts}

STYLE CONSTRAINTS:
- Tone: warm expert practical
- Sentence length: mean {X}, stdev {Y}
- DO NOT USE: {forbidden_phrases}
- Recently overused (avoid): {top_overused}

LENGTH: {target_word_count} words

Write the section. Use real examples, concrete language. No filler.
Do not include section headers — just prose.
```

### DialogueSpecialist (`agents/writing/dialogue_specialist.py`)

Used for case study dialogues. Natural conversational English — interruptions, hesitations, contractions. Must reflect each character's `speech_patterns` from CaseStudyBible.

### ExerciseWriter (`agents/writing/exercise_writer.py`)

Designs 3-5 practical exercises per chapter. Each exercise has: purpose, instructions, time required, materials needed, expected outcome, debrief questions. Must be **actually doable** — not vague advice.

### DescriptionWriter (`agents/writing/description_writer.py`)

Sets scene for case studies (the office, the meeting room, the team mood). Sensory variation — not just visual.

### ContinuityAuditor (`agents/reflection/continuity_auditor.py`)

Reads SQLite, flags inconsistencies (e.g., "Maria was described as a software engineer in Chapter 4 but a product manager in Chapter 11"). Output: JSON with severity (critical/major/minor) + suggested fixes.

### PacingCritic (`agents/reflection/pacing_critic.py`)

For non-fiction: information density check. Flags:
- Sections that dump too much theory without breathing space
- Missing examples between concepts
- Concept introduced without later reinforcement
- Chapter sections wildly off target word count

### StyleAuditor (`agents/reflection/style_auditor.py`)

Statistical analysis:
- Sentence length distribution vs StyleVoice target
- Burstiness score (target 0.5-0.7 = human range)
- POS-tag distribution
- N-gram overlap with `used_ngrams.json`
- AI-typical structure detection (tricolons, "not X, but Y" overuse, parallel-construction abuse)

Output: report + flagged passages requiring rewrite.

### LogicChecker (`agents/reflection/logic_checker.py`)

Argumentative coherence. Each chapter makes claims — checks that:
- Claims are supported by cited research or logical reasoning
- Methodology steps follow logically
- Case study illustrates the concept being taught
- Exercises actually develop the targeted skill

### AdversarialParaphraser (`agents/humanization/adversarial_paraphraser.py`)

Reference: Cheng et al. NeurIPS 2025.

For each sentence:
1. Generate 5 paraphrased variants via Claude
2. Score each with local Binoculars detector
3. Select variant with lowest AI-score
4. Replace original sentence

### StylometricMimic (`agents/humanization/stylometric_mimic.py`)

Adjusts chapter to match target author profile (optional, from `style_anchors/`). For non-fiction, could mimic authors like Daniel Goleman, Adam Grant, Brené Brown — but only if user provides legal samples for stylometric reference.

### BurstinessInjector (`agents/humanization/burstiness_injector.py`)

Rewrites paragraphs to inject sentence-length variance. Targets burstiness 0.5-0.7.

### PerplexityShaper (`agents/humanization/perplexity_shaper.py`)

Identifies low-perplexity passages via local GPT-2 and injects unusual word choices, unconventional orderings, strategic modifications.

### Detectors (`detectors/`)

| Detector | File | Backbone |
|---|---|---|
| Binoculars | `binoculars_local.py` | falcon-7b + falcon-7b-instruct |
| Fast-DetectGPT | `fast_detectgpt.py` | gpt-neo-2.7b |
| GLTR | `gltr_baseline.py` | gpt2-large |

Feedback loop:
```python
score = run_all_detectors(chapter)
if score.mean_ai_probability > 0.30:
    chapter = humanization_layer.apply(chapter, aggression="high")
if score.mean_ai_probability > 0.50:
    orchestrator.flag_for_rewrite(chapter)
```

### FinalAssembler (`orchestrator/final_assembler.py`)

**Critical step for output format.** Converts all chapter Markdown drafts to a single clean `.txt` file.

Conversion rules:
1. Strip all Markdown syntax (`#`, `*`, `_`, backticks, link syntax)
2. Part headings → ALL CAPS, surrounded by blank lines
3. Chapter headings → Title Case, prefixed with "Chapter N: ", surrounded by blank lines
4. Section breaks → single blank line (no markers)
5. Lists → convert to numbered text or comma-separated prose
6. Emphasis (`*italic*`, `**bold**`) → strip; if essential, replace with quote marks sparingly
7. Preserve paragraph structure (double newlines)
8. UTF-8 encoding, Unix line endings (`\n`)

Final layout example:
```
DEVELOPING SOFT SKILLS: A PRACTICAL METHODOLOGY FOR BETTER COMMUNICATION


PART ONE: FOUNDATIONS


Chapter 1: Why Soft Skills Matter More Than Ever

[opening prose paragraph]

[second paragraph]


Chapter 2: Self-Awareness as the Foundation

[prose]
```

Also produce `output/final_with_metadata.md` for debugging.

## Config Schema (`config.yaml`)

```yaml
project:
  title: "Developing Soft Skills: A Practical Methodology for Better Communication"
  genre: "non-fiction methodology"
  target_word_count: 150000
  target_chapters: 30
  outline_file: "book_outline.yaml"
  style_anchor: null

generation:
  parallelism: 4
  reflection_passes: 2
  humanization_intensity: "high"
  detector_threshold: 0.30
  max_rewrites_per_chapter: 3
  output_format: "txt"

models:
  orchestrator: "claude-opus-4-7"
  chapter_architect: "claude-opus-4-7"
  case_study_bible: "claude-sonnet-4-6"
  context_builder: "claude-haiku-4-5-20251001"
  style_voice: "claude-opus-4-7"
  research_agent: "claude-sonnet-4-6"
  section_writer: "claude-sonnet-4-6"
  dialogue_specialist: "claude-sonnet-4-6"
  exercise_writer: "claude-sonnet-4-6"
  description_writer: "claude-haiku-4-5-20251001"
  continuity_auditor: "claude-opus-4-7"
  pacing_critic: "claude-haiku-4-5-20251001"
  style_auditor: "claude-sonnet-4-6"
  logic_checker: "claude-sonnet-4-6"
  adversarial_paraphraser: "claude-sonnet-4-6"
  stylometric_mimic: "claude-opus-4-7"
  burstiness_injector: "claude-haiku-4-5-20251001"
  perplexity_shaper: "claude-haiku-4-5-20251001"

safety:
  max_runtime_hours: 12
  pause_on_error: true
  pause_before_full_pipeline: true
```

## Implementation Notes

1. **Use `asyncio` everywhere.** Parallelism across writers cuts runtime 4×.
2. **Enable Anthropic prompt caching** for outline, style profile, case study bible passed to every writer. Reduces input cost ~90%.
3. **Retry with exponential backoff** on all API calls.
4. **Idempotency.** If `output/drafts/chapter_15.md` exists, skip its drafting on re-run.
5. **JSONL logging** in `logs/` for every API call.
6. **Load detector models once at startup** (~15 GB total). GPU strongly recommended.
7. **Forbidden phrases** loaded from `forbidden_phrases.txt`. Update during run based on StyleAuditor flags.
8. **Context discipline.** Per-agent context under 50K tokens; use summaries between stages.
9. **Non-fiction critical:** ResearchAgent must verify citations via web_search. Never fabricate study names or authors. Mark unverified facts with `verified: false` for human review.

## Build Order for Claude Code

After each step, run the corresponding smoke test before proceeding:

1. Project skeleton (folders, empty files, `__init__.py`)
2. `requirements.txt` and `.env.example`
3. `config.yaml` template
4. `book_outline.yaml` with the 30-chapter structure (from this file)
5. SQLite schema and init script
6. `agents/base_agent.py` — shared base class
7. `orchestrator/pipeline_state.py` — state machine
8. Planning layer (5 agents) + smoke test: generate outline for chapter 1
9. Writing layer (4 agents) + smoke test: write 1 section
10. Reflection layer (4 agents) + smoke test: review 1 chapter
11. Humanization layer (4 agents) + smoke test: humanize 1 paragraph
12. Detectors (3 modules) + smoke test: score sample text
13. `orchestrator/editor_in_chief.py` — wire everything together
14. `orchestrator/final_assembler.py` — Markdown to clean txt conversion
15. `main.py` — CLI entry
16. Scripts in `scripts/`
17. `README.md` with usage examples
18. Integration test: chapter 1 end-to-end, output to `.txt`

## Required Setup Commands

```bash
pip install claude-agent-sdk anthropic spacy nltk sentence-transformers \
            torch transformers pandas tqdm python-dotenv pyyaml aiofiles

python -m spacy download en_core_web_lg
python -m nltk.downloader wordnet punkt averaged_perceptron_tagger

python scripts/download_detector_models.py
```

## Deliverable Checklist (Phase 1)

- [ ] Full file structure matching spec
- [ ] `book_outline.yaml` with 30 chapters defined
- [ ] `requirements.txt` with pinned versions
- [ ] `config.yaml` template
- [ ] All 6 shell scripts in `scripts/`
- [ ] SQLite schema init working
- [ ] `final_assembler.py` produces clean `.txt` (no Markdown leakage)
- [ ] Integration test: chapter 1 → `output/test_chapter_1.txt` passes
- [ ] README.md with usage

---

# PHASE 2 — GENERATE THE BOOK

**Run only after Phase 1 is complete and the test mode passes.**

## Pre-flight Checklist

1. **Disk space:** at least 25 GB free
2. **Memory:** 16 GB RAM minimum (32 GB recommended)
3. **GPU:** strongly recommended for detector loop
4. **Quota:** check Claude Code usage with `/usage`. Need ~25-30% of weekly Max 20x budget free.
5. **Network:** stable connection for 6-10 hours
6. **Background processes:** close anything heavy

## Verify Configuration

Confirm `config.yaml` has:
- `target_word_count: 150000`
- `target_chapters: 30`
- `output_format: "txt"`

Confirm `book_outline.yaml` lists all 30 chapters.

## Launch Command

Use `tmux` or `screen` — pipeline takes 6-10 hours:

```bash
tmux new -s softskills-book
cd softskills-book-pipeline
bash scripts/run_full_pipeline.sh
```

Detach: `Ctrl+B then D`. Reattach: `tmux attach -t softskills-book`.

## Pipeline Stages

**Stage 1 — Planning (~30-40 minutes)**
- ChapterArchitect expands each chapter outline
- CaseStudyBible creates 15-20 recurring example people
- ContextBuilder defines settings
- StyleVoice generates style profile + forbidden phrases
- ResearchAgent generates 30 factsheets with real citations

Check: `output/drafts/chapter_1_outline.json` exists.

**Stage 2 — Drafting (~3-4 hours)**
- 30 chapters × ~9 sections each = 270 sections
- 4 writers in parallel
- Each section saved to `output/drafts/chapter_N/section_M.md`

Monitor: `tail -f logs/drafting.log`

**Stage 3 — Reflection (~45-60 minutes)**
- 4 critics run in parallel per chapter
- Flagged sections trigger rewrites (max 3 per chapter)

**Stage 4 — Humanization (~1.5-2 hours)**
- For each chapter sequentially:
  - AdversarialParaphraser (heaviest)
  - StylometricMimic
  - BurstinessInjector
  - PerplexityShaper

**Stage 5 — Detector Feedback (~30-45 minutes)**
- All 3 detectors score each chapter
- AI > 30%: re-humanize harder
- AI > 50%: flag for rewrite

**Stage 6 — Assembly (~2 minutes)**
- Convert all chapter Markdown to single clean `.txt`
- Generate report
- **Output: `output/final.txt`** (deliverable)

## Monitoring

```bash
tail -f logs/pipeline.log
cat output/pipeline_state.json | jq
wc -w output/drafts/chapter_*/section_*.md
claude /usage
```

## Expected Quota Usage (Max 20x)

| Stage | Quota usage |
|---|---|
| Planning | ~3% |
| Drafting | ~12% |
| Reflection | ~4% |
| Humanization | ~6% |
| Detector loop + rewrites | ~2% |
| **Total** | **~25-30% weekly Max 20x** |

Reserve 20% buffer for unexpected rewrites.

## Final Outputs

```
output/
├── final.txt                    # 500-page book, plain text — DELIVERABLE
├── final_with_metadata.md       # internal debug version
├── report.json                  # detector scores, stylometric analysis
├── drafts/                      # keep for debugging
└── pipeline_state.json
```

Verify the `.txt`:
```bash
file output/final.txt           # should report: UTF-8 Unicode text
wc -w output/final.txt          # should be ~150,000 words
head -50 output/final.txt       # check formatting
grep -c '^#\|\*\*\|^- ' output/final.txt   # should return 0 (no Markdown leaked)
```

## Troubleshooting

**Pipeline crashes mid-run:**
- State saved in `output/pipeline_state.json`
- Re-run — resumes from checkpoint

**Hit Claude Code limit:**
- Pipeline pauses, prints reset time
- Wait, then resume

**Detector loop rejects chapter 3+ times:**
- Logged in `output/problem_chapters.json`
- Manual fix or `bash scripts/run_single_chapter.sh --chapter N --aggression max`

**Markdown leaked into final.txt:**
- Re-run `bash scripts/convert_to_txt.sh` — runs only the assembler

**Citations look fabricated:**
- ResearchAgent should have flagged unverified facts
- Check `storage/factsheets/chapter_N.json` `verified` field
- Replace unverified citations manually before re-assembly

## Post-Run Steps

```bash
cat output/report.json | jq '.summary'
less output/final.txt
bash scripts/benchmark_detector.sh --input output/final.txt
```

---

# QUICK START PROMPT FOR CLAUDE CODE

Paste this into Claude Code to begin:

> "Read this BUILD_AND_RUN.md file end-to-end. Then implement Phase 1 step by step in the exact order specified under 'Build Order for Claude Code'. After each step, run the corresponding smoke test before proceeding to the next. Use Claude Agent SDK throughout with the model routing specified in the 'Model Routing Strategy' table — do not deviate from these model assignments. Enable Anthropic prompt caching on all repeated context. Log every API call to `logs/`. The final book output must be plain `.txt` (no Markdown syntax) — make sure `final_assembler.py` strips all Markdown cleanly. Pause and ask me before any step that involves downloading the detector models (~15 GB) or running the full pipeline. When Phase 1 is complete and the integration test passes (chapter 1 → clean `.txt`), stop and report. I will then start Phase 2 separately."
