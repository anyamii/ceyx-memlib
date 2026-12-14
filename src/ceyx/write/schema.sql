CREATE TABLE IF NOT EXISTS impressions (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    day TEXT NOT NULL,
    title TEXT,
    domain TEXT,
    status TEXT NOT NULL CHECK (status IN ('active','archived','deleted','superseded')),
    manual_surface INTEGER,
    current_revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    FOREIGN KEY (id, current_revision) REFERENCES impression_revisions(impression_id, revision)
        DEFERRABLE INITIALLY DEFERRED
);
CREATE INDEX IF NOT EXISTS impressions_by_day ON impressions(owner_id, day, id);
CREATE TABLE IF NOT EXISTS impression_revisions (
    impression_id TEXT NOT NULL REFERENCES impressions(id),
    revision INTEGER NOT NULL CHECK (revision > 0),
    day TEXT NOT NULL,
    title TEXT,
    domain TEXT,
    body_md TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,
    cues_json TEXT,
    status TEXT,
    metadata_json TEXT NOT NULL,
    actor TEXT,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (impression_id, revision)
);
CREATE TABLE IF NOT EXISTS sections (
    impression_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    section_id TEXT NOT NULL,
    heading TEXT,
    summary TEXT,
    body_md TEXT NOT NULL,
    domain TEXT,
    PRIMARY KEY (impression_id, revision, ordinal),
    UNIQUE (impression_id, revision, section_id),
    FOREIGN KEY (impression_id, revision) REFERENCES impression_revisions(impression_id, revision)
);
CREATE TABLE IF NOT EXISTS legacy_ids (
    source_system TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_id TEXT NOT NULL,
    impression_id TEXT NOT NULL REFERENCES impressions(id),
    original_day TEXT NOT NULL,
    original_revision INTEGER NOT NULL,
    original_status TEXT NOT NULL,
    source_json TEXT NOT NULL,
    PRIMARY KEY (source_system, source_kind, source_id)
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    impression_id TEXT NOT NULL REFERENCES impressions(id),
    section_revision INTEGER,
    section_id TEXT,
    message_id TEXT,
    certainty TEXT NOT NULL CHECK (certainty IN ('pinned','inferred')),
    origin TEXT NOT NULL CHECK (origin IN ('auto','manual')),
    active INTEGER NOT NULL CHECK (active IN (0,1)),
    created_at TEXT,
    metadata_json TEXT NOT NULL,
    CHECK ((section_id IS NULL) = (section_revision IS NULL)),
    FOREIGN KEY (impression_id, section_revision, section_id)
        REFERENCES sections(impression_id, revision, section_id)
);
CREATE INDEX IF NOT EXISTS evidence_by_impression ON evidence(impression_id);
CREATE TABLE IF NOT EXISTS card_links (
    id TEXT PRIMARY KEY,
    impression_id TEXT NOT NULL,
    section_revision INTEGER NOT NULL,
    section_id TEXT NOT NULL,
    card_name TEXT NOT NULL,
    relation TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('auto','manual')),
    judged_by TEXT NOT NULL,
    reason TEXT NOT NULL,
    active INTEGER NOT NULL CHECK (active IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (impression_id, section_revision, section_id)
        REFERENCES sections(impression_id, revision, section_id)
);
CREATE TABLE IF NOT EXISTS card_link_skips (
    id TEXT PRIMARY KEY,
    impression_id TEXT NOT NULL,
    section_revision INTEGER NOT NULL,
    section_id TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ('no_card','uncertain','unrelated')),
    detail TEXT,
    judged_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (impression_id, section_revision, section_id)
        REFERENCES sections(impression_id, revision, section_id)
);
CREATE TABLE IF NOT EXISTS annotations (
    id TEXT PRIMARY KEY,
    impression_id TEXT NOT NULL REFERENCES impressions(id),
    revision INTEGER NOT NULL,
    body_md TEXT NOT NULL,
    author TEXT,
    role TEXT,
    deleted INTEGER NOT NULL CHECK (deleted IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS annotations_by_impression ON annotations(impression_id);
CREATE TABLE IF NOT EXISTS mutation_receipts (
    owner_id TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (owner_id, operation_id)
);
CREATE TABLE IF NOT EXISTS change_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    impression_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    op TEXT NOT NULL CHECK (op IN ('upsert','tombstone')),
    recorded_at TEXT NOT NULL,
    FOREIGN KEY (impression_id, revision) REFERENCES impression_revisions(impression_id, revision)
);
