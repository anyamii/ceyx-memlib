import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict, deque
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

DEFAULT_PATH = Path("ceyx.sqlite3")
HEADING = re.compile(r"^ {0,3}##[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SUMMARY = re.compile(r"^ {0,3}>[ \t]*摘要[：:][ \t]*(.*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
EDITABLE = {"day", "title", "domain", "body_md", "cues"}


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


def section_spans(body):
    """Yield character offsets and parsed content for each section."""
    start = offset = 0
    heading = None
    lines = []
    fence = None
    for line in body.splitlines(keepends=True):
        line_start = offset
        offset += len(line)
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
                yield start, line_start, heading, lines
            start = line_start
            heading, lines = match[1], []
        else:
            lines.append(line)
    if heading is not None or lines:
        yield start, offset, heading, lines


def parse_sections(body):
    for _, _, heading, lines in section_spans(body):
        yield heading, lines


def insert_revision(db, impression_id, revision, *, day, title, domain, body_md,
                    cues_json, status, metadata_json, actor, recorded_at, section_summaries=None):
    db.execute(
        "INSERT INTO impression_revisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (impression_id, revision, day, title, domain, body_md, sha256(body_md),
         cues_json, status, metadata_json, actor, recorded_at),
    )
    if section_summaries is not None:
        db.execute("""
            INSERT INTO sections
            SELECT impression_id, ?, ordinal, section_id, heading, summary, body_md
            FROM sections WHERE impression_id=? AND revision=?
        """, (revision, impression_id, revision - 1))
        for section_id, summary in section_summaries.items():
            updated = db.execute("""
                UPDATE sections SET summary=? WHERE impression_id=? AND revision=?
                    AND section_id=? AND heading IS NULL AND coalesce(trim(summary), '')=''
            """, (summary, impression_id, revision, section_id))
            if updated.rowcount != 1:
                raise ValueError(f"missing untitled section or existing summary: {section_id}")
        return
    previous = defaultdict(deque)
    for row in db.execute("""
        SELECT heading, section_id, summary, body_md FROM sections
        WHERE impression_id=? AND revision=(SELECT max(revision) FROM impression_revisions
          WHERE impression_id=? AND revision<?) ORDER BY ordinal
    """, (impression_id, impression_id, revision)):
        previous[row["heading"]].append(row)
    for ordinal, (heading, lines) in enumerate(parse_sections(body_md)):
        summary = SUMMARY.match(lines[0].rstrip("\r\n")) if lines and heading is not None else None
        prior = previous[heading].popleft() if previous[heading] else None
        section_id = prior["section_id"] if prior else uuid4().hex
        body = "".join(lines[1:] if summary else lines)
        value = summary[1] if summary else None
        if heading is None and prior and prior["body_md"] == body:
            value = prior["summary"]
        db.execute("INSERT INTO sections VALUES (?,?,?,?,?,?,?)",
                   (impression_id, revision, ordinal, section_id, heading, value, body))


def log_change(db, impression_id, revision, status, recorded_at):
    db.execute("""
        INSERT INTO change_log(impression_id,revision,op,recorded_at) VALUES (?,?,?,?)
    """, (impression_id, revision, "tombstone" if status == "deleted" else "upsert", recorded_at))


class CeyxStore:
    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)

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

    @staticmethod
    def _get(db, owner_id, identifier):
        row = db.execute("SELECT * FROM impressions WHERE owner_id=? AND id=?",
                         (owner_id, identifier)).fetchone()
        if row is None:
            matches = db.execute("""
                SELECT DISTINCT i.* FROM impressions i JOIN legacy_ids l ON l.impression_id=i.id
                WHERE i.owner_id=? AND l.source_system='legacy' AND l.source_id=?
            """, (owner_id, str(identifier))).fetchall()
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
              actor=None, operation_id=None):
        day = date.fromisoformat(day).isoformat()
        fields = dict(day=day, body_md=body_md, cues=cues, title=title, domain=domain)

        def apply(db):
            impression_id = uuid4().hex
            now = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (impression_id, owner_id, day, title, domain, "active", None, 1, now, now, None))
            self._append(db, impression_id, 1, fields, "active", {}, actor, now)
            return self._get(db, owner_id, impression_id)

        return self._mutate(owner_id, operation_id, ["write", fields, actor], apply)

    @staticmethod
    def _append(db, impression_id, revision, fields, status, metadata, actor, now,
                section_summaries=None):
        values = dict(fields)
        values["cues_json"] = encode(values.pop("cues"))
        insert_revision(db, impression_id, revision, **values, status=status,
                        metadata_json=encode(metadata), actor=actor, recorded_at=now,
                        section_summaries=section_summaries)
        log_change(db, impression_id, revision, status, now)

    def _change(self, owner_id, identifier, expected_updated_at, operation_id, actor,
                changes, status=None, restore_surface=False, section_summaries=None,
                expected_revision=None):
        def apply(db):
            current = self._get(db, owner_id, identifier)
            if (current["updated_at"] != expected_updated_at
                    or (expected_revision is not None and current["current_revision"] != expected_revision)):
                raise RevisionConflict(current)
            impression_id = current["id"]
            old = self._revision(db, impression_id, current["current_revision"])
            fields = {key: old[key] for key in EDITABLE}
            new_fields = fields | changes
            new_status = status or current["status"]
            surface = 1 if restore_surface else current["manual_surface"]
            if (section_summaries is None and new_status == current["status"]
                    and fields == new_fields and surface == current["manual_surface"]):
                return current
            previous = datetime.fromisoformat(current["updated_at"])
            if previous.tzinfo is None:
                previous = previous.replace(tzinfo=timezone.utc)
            now = max(datetime.now(timezone.utc), previous + timedelta(microseconds=1)).isoformat()
            deleted = (current["deleted_at"] or now) if new_status == "deleted" else None
            revision = current["current_revision"] + 1
            metadata = old["metadata"]
            self._append(db, impression_id, revision, new_fields, new_status, metadata, actor, now,
                         section_summaries=section_summaries)
            db.execute("""
                INSERT INTO evidence
                SELECT lower(hex(randomblob(16))), e.impression_id, ?, e.section_id,
                       e.message_id, e.certainty, e.origin, e.active, e.created_at, e.metadata_json
                FROM evidence e
                JOIN sections old ON old.impression_id=e.impression_id
                    AND old.revision=e.section_revision AND old.section_id=e.section_id
                JOIN sections new ON new.impression_id=old.impression_id
                    AND new.revision=? AND new.section_id=old.section_id
                    AND new.body_md=old.body_md
                WHERE e.impression_id=? AND e.section_revision=? AND e.active=1
            """, (revision, revision, impression_id, current["current_revision"]))
            # Links and skip decisions follow unchanged sections into the new revision.
            for table, columns, active in (
                ("card_links", "card_name, relation, origin, judged_by, reason, active, created_at, updated_at",
                 "AND a.active=1"),
                ("card_link_skips", "reason, detail, judged_by, created_at", ""),
            ):
                db.execute(f"""
                    INSERT INTO {table}
                    SELECT lower(hex(randomblob(16))), a.impression_id, ?, a.section_id, {columns}
                    FROM {table} a
                    JOIN sections old ON old.impression_id=a.impression_id
                        AND old.revision=a.section_revision AND old.section_id=a.section_id
                    JOIN sections new ON new.impression_id=old.impression_id
                        AND new.revision=? AND new.section_id=old.section_id
                        AND new.body_md=old.body_md
                    WHERE a.impression_id=? AND a.section_revision=? {active}
                """, (revision, revision, impression_id, current["current_revision"]))
            if section_summaries is not None:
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
        if expected_revision is not None:
            request.append(expected_revision)
        if section_summaries is not None:
            request = ["set_untitled_summaries", identifier, expected_updated_at, actor,
                       section_summaries]
        return self._mutate(owner_id, operation_id, request, apply)

    def set_untitled_summaries(self, identifier, *, owner_id, expected_updated_at, summaries,
                               operation_id=None, actor=None):
        """Append a revision with new summaries for existing untitled sections."""
        summaries = dict(summaries)
        if not summaries or any(not isinstance(value, str) or not value.strip()
                                for value in summaries.values()):
            raise ValueError("expected nonempty untitled section summaries")
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor,
                            {}, section_summaries=summaries)

    def edit(self, identifier, *, owner_id, expected_updated_at, operation_id=None, actor=None,
             expected_revision=None, **changes):
        if changes.keys() - EDITABLE:
            raise TypeError("unsupported impression fields")
        if "day" in changes:
            changes["day"] = date.fromisoformat(changes["day"]).isoformat()
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor, changes,
                            expected_revision=expected_revision)

    def set_status(self, identifier, *, owner_id, expected_updated_at, status,
                   restore_surface=False, operation_id=None, actor=None, expected_revision=None):
        if status not in {"active", "archived", "deleted"} or (restore_surface and status != "active"):
            raise ValueError("invalid status or surface restoration")
        return self._change(owner_id, identifier, expected_updated_at, operation_id, actor,
                            {}, status, restore_surface, expected_revision=expected_revision)

    def read(self, identifier, *, owner_id, revision=None, with_evidence=False):
        with self.transaction() as db:
            result = self._get(db, owner_id, identifier)
            if revision is None:
                revision = result["current_revision"]
            else:
                result.pop("updated_at")
            keys = (result["id"], revision)
            result["revision"] = self._revision(db, *keys)
            result["sections"] = [dict(row) for row in db.execute("""
                SELECT * FROM sections WHERE impression_id=? AND revision=? ORDER BY ordinal
            """, keys)]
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
