-- Continuity database schema for soft-skills book generator.
-- Tracks recurring case-study people, settings, and per-chapter facts.

CREATE TABLE IF NOT EXISTS case_study_people (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER,
    occupation TEXT,
    personality_description TEXT,
    communication_style TEXT,
    recurring_challenge TEXT,
    speech_patterns TEXT,
    appears_in_chapters TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS contexts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    team_dynamics TEXT,
    recurring_details TEXT,
    used_in_chapters TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chapter_state (
    chapter_id INTEGER PRIMARY KEY,
    title TEXT,
    status TEXT,
    draft_path TEXT,
    word_count INTEGER,
    last_detector_score REAL,
    rewrite_count INTEGER DEFAULT 0,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS used_concepts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id INTEGER,
    concept TEXT,
    first_introduced_in INTEGER,
    UNIQUE(chapter_id, concept)
);

CREATE TABLE IF NOT EXISTS continuity_flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id INTEGER,
    severity TEXT,
    description TEXT,
    suggested_fix TEXT,
    resolved INTEGER DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_people_appears ON case_study_people(appears_in_chapters);
CREATE INDEX IF NOT EXISTS idx_chapter_state ON chapter_state(status);
