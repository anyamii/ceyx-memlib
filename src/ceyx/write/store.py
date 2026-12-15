import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

DEFAULT_PATH = Path(os.environ.get("CEYX_DB_PATH", "ceyx.db"))
HEADING = re.compile(r"^ {0,3}##[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SUMMARY = re.compile(r"^ {0,3}>[ \t]*摘要[：:][ \t]*(.*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
DATE_PATTERN = re.compile(r"(?<!\d)(20\d\d)[年./-](\d{1,2})[月./-](\d{1,2})(?!\d)")
EDITABLE = {"day", "title", "domain", "body_md", "cues"}


def title_day(title):
    for match in DATE_PATTERN.finditer(title or ""):
        try:
            return date(*map(int, match.groups())).isoformat()
        except ValueError:
            pass
    return None


class RevisionConflict(ValueError):
    def __init__(self, current):
        self.current = current
        super().__init__("impression has changed")


class OperationConflict(ValueError):
    pass


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_sections(body):
    heading = None
    lines = []
    fence = None
    for line in body.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        marker = FENCE.match(text)
        if marker:
            run, trailing = marker.groups()
            if fence is None:
                fence = run
            elif run.startswith(fence) and not trailing.strip():
                fence = None
            lines.append(line)
            continue
        match = HEADING.match(text) if fence is None else None
        if match:
            if heading is not None or lines:
                yield heading, lines
            heading, lines = match[1], []
        else:
            lines.append(line)
    if heading is not None or lines:
        yield heading, lines


def migrate_section_domain(db):
    """Add the optional override inside the caller's write transaction."""
    if not any(row[1] == "domain" for row in db.execute("PRAGMA table_info(sections)")):
        db.execute("ALTER TABLE sections ADD COLUMN domain TEXT")


def validate_domains(domains):
    if any(value is not None and (not isinstance(value, str) or not value.strip())
           for value in domains.values()):
        raise ValueError("section domain must be a nonempty string or null")


def insert_revision(db, impression_id, revision, *, day, title, domain, body_md,
                    cues_json, status, metadata_json, actor, recorded_at, section_summaries=None,
                    section_domains=None, domain_updates=None):
    db.execute(
        "INSERT INTO impression_revisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (impression_id, revision, day, title, domain, body_md, sha256(body_md),
         cues_json, status, metadata_json, actor, recorded_at),
    )
    if section_summaries is not None or domain_updates is not None:
        db.execute("""
            INSERT INTO sections
            SELECT impression_id, ?, ordinal, section_id, heading, summary, body_md, domain
            FROM sections WHERE impression_id=? AND revision=?
        """, (revision, impression_id, revision - 1))
        for section_id, summary in (section_summaries or {}).items():
            updated = db.execute("""
                UPDATE sections SET summary=? WHERE impression_id=? AND revision=?
                    AND section_id=? AND heading IS NULL AND coalesce(trim(summary), '')=''
            """, (summary, impression_id, revision, section_id))
            if updated.rowcount != 1:
                raise ValueError(f"missing untitled section or existing summary: {section_id}")
        for section_id, value in (domain_updates or {}).items():
            updated = db.execute("""
                UPDATE sections SET domain=? WHERE impression_id=? AND revision=? AND section_id=?
            """, (value, impression_id, revision, section_id))
            if updated.rowcount != 1:
                raise ValueError(f"missing section: {section_id}")
        return
    section_domains = section_domains or {}
    parsed = []
    for heading, lines in parse_sections(body_md):
        summary = SUMMARY.match(lines[0].rstrip("\r\n")) if lines and heading is not None else None
        body = "".join(lines[1:] if summary else lines)
        parsed.append((heading, body, summary[1] if summary else None))
    heading_counts = Counter(heading for heading, _, _ in parsed)
    for heading in section_domains:
        if heading_counts[heading] != 1:
            raise ValueError(
                f"expected exactly one section with title: {heading}; "
                "give the sections distinct titles or use ceyx_set_section_domain with section_id"
            )

    previous = list(db.execute("""
        SELECT s.*, r.domain AS scene_domain, r.body_md AS scene_body
        FROM sections s JOIN impression_revisions r USING (impression_id, revision)
        WHERE impression_id=? AND revision=(SELECT max(revision) FROM impression_revisions
          WHERE impression_id=? AND revision<?) ORDER BY ordinal
    """, (impression_id, impression_id, revision)))
    paired, ambiguous = pair_sections(previous, parsed, body_md)
    used = set(paired.values())
    unmatched_private = {
        row["section_id"] for index, row in enumerate(previous)
        if index not in used and effective_domain(row["domain"], row["scene_domain"]) == "intimacy"
    }
    replacements = 0
    rows = []
    private_bodies = {
        normalize_body(row["body_md"]) for row in previous
        if effective_domain(row["domain"], row["scene_domain"]) == "intimacy"
    }
    for index, (heading, body, summary) in enumerate(parsed):
        normalized = normalize_body(body)
        prior = previous[paired[index]] if index in paired else None
        explicit = heading in section_domains
        if prior is not None:
            # Identity wins over inferred content. A title override never changes
            # a matched section, and a scene default cannot downgrade it either.
            if explicit:
                raise ValueError(f"use section_id to change an existing section domain: {heading}")
            override = prior["domain"]
            if (effective_domain(override, prior["scene_domain"]) == "intimacy"
                    and effective_domain(override, domain) != "intimacy"):
                raise ValueError(
                    f"set the domain explicitly with ceyx_set_section_domain and section_id "
                    f"{prior['section_id']} before changing the scene domain"
                )
        elif explicit:
            override = section_domains[heading]
            replacements += effective_domain(override, domain) == "intimacy"
        elif index in ambiguous:
            raise ValueError(
                "confirm ambiguous sections by giving them distinct titles and specifying "
                "section_domains; to remove a private section first change its domain "
                "with ceyx_set_section_domain using section_id"
            )
        else:
            # Content can only add intimacy to an unpaired section. Each old
            # private section still needs a distinct match or confirmed replacement.
            override = "intimacy" if normalized in private_bodies else None
        if (normalized and normalized in private_bodies
                and effective_domain(override, domain) != "intimacy"
                and (prior is None or normalize_body(prior["body_md"]) != normalized)):
            raise ValueError(
                "edit would copy an intimacy body into a non-intimacy section; "
                "set the destination domain with ceyx_set_section_domain using section_id "
                "or set intimacy in section_domains for a new title"
            )
        same_title = prior is not None and prior["heading"] == heading
        section_id = prior["section_id"] if same_title else uuid4().hex
        if heading is None and same_title and prior["body_md"] == body:
            summary = prior["summary"]
        rows.append((impression_id, revision, index, section_id, heading, summary, body, override))

    if len(unmatched_private) > replacements:
        raise ValueError(
            "edit would remove unmatched intimacy sections; specify intimacy in section_domains "
            "for distinct new titles that replace them, or change the old domains first "
            "with ceyx_set_section_domain using section_id: " + ", ".join(sorted(unmatched_private))
        )
    db.executemany("INSERT INTO sections VALUES (?,?,?,?,?,?,?,?)", rows)


def effective_domain(override, scene_domain):
    return scene_domain if override is None else override


def normalize_body(body):
    return " ".join(body.split())


def pair_sections(previous, parsed, body_md):
    if previous and previous[0]["scene_body"] == body_md:
        return {index: index for index in range(len(parsed))}, set()

    old_titles = defaultdict(list)
    new_titles = defaultdict(list)
    for index, row in enumerate(previous):
        old_titles[row["heading"]].append(index)
    for index, (heading, _, _) in enumerate(parsed):
        new_titles[heading].append(index)

    paired = {}
    used = set()

    def bind(new, old):
        paired[new] = old
        used.add(old)

    def match_body(old_indices, new_indices):
        old_bodies = defaultdict(list)
        new_bodies = defaultdict(list)
        for index in old_indices:
            old_bodies[normalize_body(previous[index]["body_md"])].append(index)
        for index in new_indices:
            new_bodies[normalize_body(parsed[index][1])].append(index)
        for body, new in new_bodies.items():
            old = old_bodies.get(body, ())
            if body and len(new) == len(old) == 1:
                bind(new[0], old[0])

    # Match same-title content first. Reserve unambiguous same-title slots
    # before considering renames, even when the new body occurs elsewhere.
    for heading, new in new_titles.items():
        old = old_titles[heading]
        match_body(old, new)
        remaining_old = [index for index in old if index not in used]
        remaining_new = [index for index in new if index not in paired]
        if len(remaining_old) == len(remaining_new) == 1:
            bind(remaining_new[0], remaining_old[0])

    old_surplus = [
        index for heading, old in old_titles.items()
        if sum(index not in used for index in old) > sum(index not in paired for index in new_titles[heading])
        for index in old if index not in used
    ]
    new_surplus = [
        index for heading, new in new_titles.items()
        if sum(index not in paired for index in new) > sum(index not in used for index in old_titles[heading])
        for index in new if index not in paired
    ]
    match_body(old_surplus, new_surplus)

    ambiguous = set()
    for heading, new in new_titles.items():
        old = [index for index in old_titles[heading] if index not in used]
        remaining = [index for index in new if index not in paired]
        if len({previous[index]["domain"] for index in old}) > 1:
            # Mixed-domain duplicates have no safe positional identity.
            ambiguous.update(remaining)
        else:
            for new_index, old_index in zip(remaining, old):
                bind(new_index, old_index)
    return paired, ambiguous


def log_change(db, impression_id, revision, status, recorded_at):
    db.execute("""
        INSERT INTO change_log(impression_id,revision,op,recorded_at) VALUES (?,?,?,?)
    """, (impression_id, revision, "tombstone" if status == "deleted" else "upsert", recorded_at))


class CeyxStore:
    def __init__(self, path=DEFAULT_PATH, *, legacy_source=None):
        self.path = Path(path)
        self.legacy_source = legacy_source

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def initialize(self):
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("BEGIN;\n" + Path(__file__).with_name("schema.sql").read_text() + "\nCOMMIT;")

    @contextmanager
    def transaction(self, *, write=False):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                migrate_section_domain(db)
            yield db

    def _mutate(self, owner_id, operation_id, request, apply):
        fingerprint = sha256(encode(request))
        with self.transaction(write=True) as db:
            if operation_id is not None:
                saved = db.execute("""
                    SELECT request_sha256,result_json FROM mutation_receipts
                    WHERE owner_id=? AND operation_id=?
                """, (owner_id, operation_id)).fetchone()
                if saved:
                    if saved["request_sha256"] != fingerprint:
                        raise OperationConflict("operation_id already used for a different request")
                    return json.loads(saved["result_json"])
            result = apply(db)
            if operation_id is not None:
                db.execute("INSERT INTO mutation_receipts VALUES (?,?,?,?)",
                           (owner_id, operation_id, fingerprint, encode(result)))
            return result

    def _get(self, db, owner_id, identifier):
        row = db.execute("SELECT * FROM impressions WHERE owner_id=? AND id=?",
                         (owner_id, identifier)).fetchone()
        if row is None:
            matches = db.execute("""
                SELECT DISTINCT i.* FROM impressions i JOIN legacy_ids l ON l.impression_id=i.id
                WHERE i.owner_id=? AND (? IS NULL OR l.source_system=?) AND l.source_id=?
            """, (owner_id, self.legacy_source, self.legacy_source, str(identifier))).fetchall()
            if len(matches) > 1:
                raise ValueError("ambiguous legacy ID")
            if not matches:
                raise KeyError(identifier)
            row = matches[0]
        return dict(row)

    @staticmethod
    def _revision(db, impression_id, revision):
        row = db.execute("""
            SELECT * FROM impression_revisions WHERE impression_id=? AND revision=?
        """, (impression_id, revision)).fetchone()
        if row is None:
            raise KeyError(revision)
        result = dict(row)
        cues = result.pop("cues_json")
        result["cues"] = json.loads(cues) if cues is not None else None
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result

    def write(self, *, owner_id, day, body_md, cues, title=None, domain="general",
              actor=None, operation_id=None, section_domains=None):
        section_domains = dict(section_domains or {})
        validate_domains(section_domains)
        day = date.fromisoformat(day).isoformat()
        fields = dict(day=day, body_md=body_md, cues=cues, title=title, domain=domain)

        def apply(db):
            impression_id = uuid4().hex
            now = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (impression_id, owner_id, day, title, domain, "active", None, 1, now, now, None))
            self._append(db, impression_id, 1, fields, "active", {}, actor, now,
                         section_domains=section_domains)
            return self._get(db, owner_id, impression_id)

        request = ["write", fields, actor]
        if section_domains:
            request.append(section_domains)
        return self._mutate(owner_id, operation_id, request, apply)

    @staticmethod
    def _append(db, impression_id, revision, fields, status, metadata, actor, now,
                section_summaries=None, section_domains=None, domain_updates=None):
        values = dict(fields)
        values["cues_json"] = encode(values.pop("cues"))
        insert_revision(db, impression_id, revision, **values, status=status,
                        metadata_json=encode(metadata), actor=actor, recorded_at=now,
                        section_summaries=section_summaries, section_domains=section_domains,
                        domain_updates=domain_updates)
        log_change(db, impression_id, revision, status, now)

    def _change(self, owner_id, identifier, expected_updated_at, operation_id, actor,
                changes, status=None, restore_surface=False, section_summaries=None,
                section_domains=None, domain_updates=None, expected_revision=None):
        section_only = section_summaries is not None or domain_updates is not None
        def apply(db):
            current = self._get(db, owner_id, identifier)
            if (current["updated_at"] != expected_updated_at or
                    (expected_revision is not None and current["current_revision"] != expected_revision)):
                raise RevisionConflict(current)
            impression_id = current["id"]
            old = self._revision(db, impression_id, current["current_revision"])
            fields = {key: old[key] for key in EDITABLE}
            new_fields = fields | changes
            new_status = status or current["status"]
            surface = 1 if restore_surface else current["manual_surface"]
            if (not section_only and not section_domains and new_status == current["status"]
                    and fields == new_fields and surface == current["manual_surface"]):
                return current
            previous = datetime.fromisoformat(current["updated_at"])
            if previous.tzinfo is None:
                previous = previous.replace(tzinfo=timezone.utc)
            now = max(datetime.now(timezone.utc), previous + timedelta(microseconds=1)).isoformat()
            deleted = (current["deleted_at"] or now) if new_status == "deleted" else None
            revision = current["current_revision"] + 1
            self._append(db, impression_id, revision, new_fields, new_status, old["metadata"], actor, now,
                         section_summaries=section_summaries, section_domains=section_domains,
                         domain_updates=domain_updates)
            if (new_status == current["status"] and surface == current["manual_surface"]
                    and new_fields["day"] == old["day"]):
                section_records = (
                    ("evidence", "r.message_id, r.certainty, r.origin, r.active, r.created_at, r.metadata_json",
                     "AND r.active=1"),
                    ("card_links", "r.card_name, r.relation, r.origin, r.judged_by, r.reason, "
                     "r.active, r.created_at, r.updated_at", "AND r.active=1"),
                    ("card_link_skips", "r.reason, r.detail, r.judged_by, r.created_at", ""),
                )
                for table, fields_sql, active_filter in section_records:
                    db.execute(f"""
                        INSERT INTO {table}
                        SELECT lower(hex(randomblob(16))), r.impression_id, n.revision, r.section_id,
                               {fields_sql}
                        FROM {table} r
                        JOIN sections p ON p.impression_id=r.impression_id
                            AND p.revision=r.section_revision AND p.section_id=r.section_id
                        JOIN sections n ON n.impression_id=p.impression_id
                            AND n.revision=? AND n.section_id=p.section_id
                        WHERE r.impression_id=? AND r.section_revision=? {active_filter}
                            AND n.body_md=p.body_md AND coalesce(n.domain, ?) IS coalesce(p.domain, ?)
                    """, (revision, impression_id, revision - 1, new_fields["domain"], old["domain"]))
            if section_only:
                db.execute("UPDATE impressions SET current_revision=?,updated_at=? WHERE id=?",
                           (revision, now, impression_id))
            else:
                db.execute("""
                    UPDATE impressions SET day=?,title=?,domain=?,status=?,manual_surface=?,
                        current_revision=?,updated_at=?,deleted_at=? WHERE id=?
                """, (new_fields["day"], new_fields["title"], new_fields["domain"],
                      new_status, surface, revision, now, deleted, impression_id))
            return self._get(db, owner_id, impression_id)

        request = ["change", identifier, expected_updated_at, actor, changes, status, restore_surface]
        if section_summaries is not None:
            request = ["set_untitled_summaries", identifier, expected_updated_at, actor,
                       section_summaries]
        if section_domains:
            request.append(section_domains)
        if domain_updates is not None:
            request = ["set_section_domains", identifier, expected_updated_at, actor, domain_updates]
        if expected_revision is not None:
            request.append({"expected_revision": expected_revision})
        return self._mutate(owner_id, operation_id, request, apply)

    def set_untitled_summaries(self, identifier, *, owner_id, expected_updated_at, summaries,
                               operation_id=None, actor=None, expected_revision=None):
        """Append a revision with new summaries for existing untitled sections."""
        summaries = dict(summaries)
        if not summaries or any(not isinstance(value, str) or not value.strip()
                                for value in summaries.values()):
            raise ValueError("expected nonempty untitled section summaries")
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor,
                            {}, section_summaries=summaries, expected_revision=expected_revision)

    def set_section_domains(self, identifier, *, owner_id, expected_updated_at, domains,
                            operation_id=None, actor=None, expected_revision=None):
        domains = dict(domains)
        if not domains:
            raise ValueError("expected nonempty section domains")
        validate_domains(domains)
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor,
                            {}, domain_updates=domains, expected_revision=expected_revision)

    def edit(self, identifier, *, owner_id, expected_updated_at, operation_id=None, actor=None,
             section_domains=None, expected_revision=None, **changes):
        section_domains = dict(section_domains or {})
        validate_domains(section_domains)
        if changes.keys() - EDITABLE:
            raise TypeError("unsupported impression fields")
        if "day" in changes:
            changes["day"] = date.fromisoformat(changes["day"]).isoformat()
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor, changes,
                            section_domains=section_domains, expected_revision=expected_revision)

    def set_status(self, identifier, *, owner_id, expected_updated_at, status,
                   restore_surface=False, operation_id=None, actor=None):
        if status not in {"active", "archived", "deleted"} or (restore_surface and status != "active"):
            raise ValueError("invalid status or surface restoration")
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor,
                            {}, status, restore_surface)

    def read(self, identifier, *, owner_id, revision=None, with_evidence=False):
        with self.transaction() as db:
            result = self._get(db, owner_id, identifier)
            revision = result["current_revision"] if revision is None else revision
            keys = (result["id"], revision)
            result["revision"] = self._revision(db, *keys)
            result["sections"] = [dict(row) for row in db.execute("""
                SELECT * FROM sections WHERE impression_id=? AND revision=? ORDER BY ordinal
            """, keys)]
            for section in result["sections"]:
                if section.get("domain") is None:
                    section["domain"] = result["revision"]["domain"]
            if with_evidence:
                result["evidence"] = [dict(row) for row in db.execute("""
                    SELECT * FROM evidence WHERE impression_id=? AND active=1
                        AND (section_revision IS NULL OR section_revision=?) ORDER BY id
                """, keys)]
            return result

    def list_by_date(self, *, owner_id, start, end=None, status="active"):
        end = start if end is None else end
        start = date.fromisoformat(start).isoformat()
        end = date.fromisoformat(end).isoformat()
        with self.transaction() as db:
            return [dict(row) for row in db.execute("""
                SELECT * FROM impressions WHERE owner_id=? AND day BETWEEN ? AND ?
                    AND (? IS NULL OR status=?) ORDER BY day,id
            """, (owner_id, start, end, status, status))]
