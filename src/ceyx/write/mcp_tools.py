"""Ceyx tools for a revision store."""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.tools import Tool
from mcp.types import TextContent
from pydantic import Field

from .store import CeyxStore, OperationConflict, RevisionConflict, encode, log_change, sha256, title_day

Status = Literal["active", "archived", "deleted"]
Identifier = str | int


class Uninitialized(Exception):
    pass


class ExistingCeyxStore(CeyxStore):
    def _connect(self):
        try:
            db = sqlite3.connect(self.path.absolute().as_uri() + "?mode=rw", uri=True)
        except sqlite3.OperationalError:
            if not self.path.exists():
                raise Uninitialized from None
            raise
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def check_initialized(self):
        with closing(self._connect()) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='impressions'").fetchone():
                raise Uninitialized


def _request_meta(ctx: Context):
    try:
        return ctx.request_context.meta if ctx is not None else None
    except ValueError:
        return None


def operation(ctx: Context):
    meta = _request_meta(ctx)
    value = getattr(meta, "toolUseId", None) or getattr(meta, "toolUseID", None)
    if isinstance(value, str) and value:
        return {"operation_id": value}
    return {}


class CeyxTools:
    def __init__(self, store, threads, check_messages, *, owner, local_timezone=timezone.utc):
        self.owner = owner
        self.local_timezone = local_timezone
        self.store = store
        self.threads = Path(threads)
        self.check_messages = check_messages

    def register(self, server):
        registry = []
        for fn, description in (
            (self.ceyx_write_scene, "创建 Ceyx 日印象"),
            (self.ceyx_edit_scene, "按更新时间编辑 Ceyx 日印象"),
            (self.ceyx_set_lead_summary, "为 Ceyx 日印象无标题开场段补摘要"),
            (self.ceyx_set_section_domain, "按节 ID 设置 Ceyx 日印象的节域"),
            (self.ceyx_read, "读取 Ceyx 日印象或历史修订"),
            (self.ceyx_list, "按日期和状态列出 Ceyx 日印象"),
            (self.ceyx_set_status, "按更新时间设置 Ceyx 日印象状态"),
            (self.ceyx_bind_evidence, "为 Ceyx 日印象绑定原话"),
            (self.ceyx_link_card, "为 Ceyx 日印象的一节挂线卡"),
            (self.ceyx_skip_card, "记录 Ceyx 日印象的一节未挂卡的原因"),
        ):
            tool = Tool.from_function(fn, description=description, structured_output=False)
            server.add_tool(fn, description=description, structured_output=False)
            registry.append(dict(tool_name=tool.name, description=description, input_schema=tool.parameters))
        return registry

    def _call(self, run):
        try:
            self.store.check_initialized()
            data = run()
            return [TextContent(type="text", text=encode(data))]
        except Uninitialized:
            return [TextContent(type="text", text="Ceyx 正本未初始化")]
        except RevisionConflict as exc:
            current = exc.current
            return [TextContent(type="text", text=encode({
                "error": "revision_conflict", "id": current["id"],
                "revision": current["current_revision"], "updated_at": current["updated_at"],
            }))]
        except (KeyError, OperationConflict, ValueError) as exc:
            return [TextContent(type="text", text=encode({"error": str(exc)}))]

    def _view(self, id, revision=None, with_evidence=False, updated_at=None, *, full=False, historical=False):
        row = self.store.read(id, owner_id=self.owner, revision=revision, with_evidence=with_evidence)
        version = row.pop("revision")
        sections = row.pop("sections")
        fields = ("day", "title", "domain", "status", "body_md", "cues") if full else (
            "day", "title", "domain", "status",
        )
        result = {key: version[key] for key in fields}
        result.update(id=row["id"], revision=version["revision"],
                      sections=[{key: section[key] for key in ("section_id", "heading", "summary", "domain")}
                                for section in sections])
        if historical or version["revision"] != row["current_revision"]:
            recorded_at = version["recorded_at"]
            if recorded_at == row["updated_at"]:
                # Preserve the instant without returning the current write token verbatim.
                stamp = datetime.fromisoformat(recorded_at)
                recorded_at = stamp.isoformat(sep="T" if recorded_at[10:11] == " " else " ")
            result.update(is_historical=True, recorded_at=recorded_at)
        else:
            result["updated_at"] = updated_at or row["updated_at"]
            if full:
                result["is_historical"] = False
        if full:
            result["section_body_sha256"] = {
                section["section_id"]: sha256(section["body_md"]) for section in sections
            }
        if with_evidence:
            result["evidence"] = row["evidence"]
        return result

    def _mutation_view(self, row):
        return self._view(row["id"], row["current_revision"], updated_at=row["updated_at"])

    def ceyx_write_scene(self, content: str, cues: list[str], date: str | None = None,
                         title: str | None = None, domain: str = "general", ctx: Context = None,
                         section_domains: dict[str, str] | None = None):
        return self._call(lambda: self._mutation_view(self.store.write(
            owner_id=self.owner, body_md=content, cues=cues, title=title, domain=domain, actor=self.owner,
            section_domains=section_domains,
            day=date if date is not None else title_day(title) or datetime.now(self.local_timezone).date().isoformat(),
            **operation(ctx),
        )))

    def ceyx_edit_scene(self, id: Identifier, expected_updated_at: str, content: str | None = None,
                        title: str | None = None, cues: list[str] | None = None, date: str | None = None,
                        ctx: Context = None, section_domains: dict[str, str] | None = None,
                        expected_revision: int | None = None):
        changes = {key: value for key, value in dict(body_md=content, title=title, cues=cues, day=date).items()
                   if value is not None}
        return self._call(lambda: self._mutation_view(self.store.edit(
            id, owner_id=self.owner, expected_updated_at=expected_updated_at, actor=self.owner,
            section_domains=section_domains, expected_revision=expected_revision,
            **operation(ctx), **changes,
        )))

    def ceyx_set_lead_summary(self, id: Identifier, expected_updated_at: str,
                              summaries: dict[str, str], ctx: Context = None,
                              expected_revision: int | None = None):
        return self._call(lambda: self._mutation_view(self.store.set_untitled_summaries(
            id, owner_id=self.owner, expected_updated_at=expected_updated_at, summaries=summaries,
            actor=self.owner, expected_revision=expected_revision, **operation(ctx),
        )))

    def ceyx_set_section_domain(self, id: Identifier, expected_updated_at: str,
                                domains: dict[str, str | None], ctx: Context = None,
                                expected_revision: int | None = None):
        return self._call(lambda: self._mutation_view(self.store.set_section_domains(
            id, owner_id=self.owner, expected_updated_at=expected_updated_at, domains=domains,
            actor=self.owner, expected_revision=expected_revision, **operation(ctx),
        )))

    def ceyx_read(self, id: Identifier, revision: int | None = None, with_evidence: bool = False):
        return self._call(lambda: self._view(id, revision, with_evidence, full=True, historical=revision is not None))

    def ceyx_list(self, from_: Annotated[str, Field(validation_alias="from")], to: str,
                  status: Literal["active", "archived", "deleted", "superseded"] = "active"):
        return self._call(lambda: [
            self._mutation_view(row)
            for row in self.store.list_by_date(owner_id=self.owner, start=from_, end=to, status=status)
        ])

    def ceyx_set_status(self, id: Identifier, expected_updated_at: str, status: Status, ctx: Context = None):
        return self._call(lambda: self._mutation_view(self.store.set_status(
            id, owner_id=self.owner, expected_updated_at=expected_updated_at, status=status, actor=self.owner,
            **operation(ctx),
        )))

    def _card_exists(self, name):
        for path in self.threads.glob("*.md"):
            if path.name == "README.md" or not path.is_file():
                continue
            try:
                lines = iter(path.read_text(encoding="utf-8").splitlines())
            except (UnicodeError, OSError):
                continue
            if next(lines, "").strip() != "---":
                continue
            for line in lines:
                if line.strip() == "---":
                    break
                if not line.startswith("name:"):
                    continue
                value = line.partition(":")[2].strip()
                if value.startswith('"'):
                    try:
                        parsed, end = json.JSONDecoder().raw_decode(value)
                    except ValueError:
                        break
                    rest = value[end:].strip()
                    if rest and not rest.startswith("#"):
                        break
                elif value.startswith("'"):
                    quoted = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:#.*)?", value)
                    if not quoted:
                        break
                    parsed = quoted[1].replace("''", "'")
                else:
                    parsed = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
                if parsed == name and parsed:
                    return True
                break
        return False

    def _attach(self, id, section_id, action, payload, ctx, *, expected_revision=None,
                expected_section_body_sha256=None, auto_revision=None):
        def apply(db):
            row = self.store._get(db, self.owner, id)
            keys = (row["id"], row["current_revision"], section_id)
            if expected_revision is not None and expected_revision != row["current_revision"]:
                raise ValueError("日印象修订已变更，需要重审")
            if expected_section_body_sha256 is not None and section_id is None:
                raise ValueError("校验节正文哈希需要 section_id")
            if section_id is not None:
                section = db.execute(
                    "SELECT body_md FROM sections WHERE impression_id=? AND revision=? AND section_id=?",
                    keys,
                ).fetchone()
                if expected_section_body_sha256 is not None and (
                    section is None or sha256(section["body_md"]) != expected_section_body_sha256
                ):
                    raise ValueError("节正文已变更或节已不存在，需要重审")
                if section is None:
                    raise ValueError("section_id 不在当前修订中")
            if row["status"] == "deleted":
                raise ValueError("日印象已删除")
            now = datetime.now(timezone.utc).isoformat()
            if action == "bind":
                message_ids, certainty = payload
                message_ids = list(dict.fromkeys(map(str, message_ids)))
                self.check_messages(message_ids)
                evidence_keys = keys if section_id is not None else (row["id"], None, None)
                inserted = db.executemany(
                    "INSERT INTO evidence SELECT ?,?,?,?,?,?,'manual',1,?,'{}' "
                    "WHERE NOT EXISTS (SELECT 1 FROM evidence WHERE impression_id=? "
                    "AND section_revision IS ? AND section_id IS ? AND message_id=? "
                    "AND certainty=? AND origin='manual' AND active=1)",
                    [(uuid4().hex, *evidence_keys, message_id, certainty, now,
                      *evidence_keys, message_id, certainty) for message_id in message_ids],
                )
                if inserted.rowcount == 0:
                    return row
            elif action == "link":
                card, reason, *sources = payload
                source = sources[0] if sources else "manual"
                if sources and (row["status"] != "active" or (
                    auto_revision is not None and row["current_revision"] != auto_revision
                )):
                    raise ValueError("日印象已变更")
                if db.execute(
                    "SELECT 1 FROM card_links WHERE impression_id=? AND section_revision=? "
                    "AND section_id=? AND card_name=? AND active=1",
                    (*keys, card),
                ).fetchone():
                    return row
                if not self._card_exists(card):
                    raise ValueError("线卡不存在")
                db.execute("INSERT INTO card_links VALUES (?,?,?,?,?,'related',?,?,?,1,?,?)",
                           (uuid4().hex, *keys, card, "auto" if sources else "manual",
                            source if sources else self.owner, reason, now, now))
            else:
                reason, detail = payload
                db.execute("INSERT INTO card_link_skips VALUES (?,?,?,?,?,?,?,?)",
                           (uuid4().hex, *keys, reason, detail, self.owner, now))
            log_change(db, row["id"], row["current_revision"], row["status"], now)
            return row

        request = [action, id, section_id, payload]
        if expected_revision is not None or expected_section_body_sha256 is not None:
            request.append(dict(expected_revision=expected_revision,
                                expected_section_body_sha256=expected_section_body_sha256))
        return self._call(lambda: self._mutation_view(self.store._mutate(
            self.owner, operation(ctx).get("operation_id"), request, apply,
        )))

    def ceyx_bind_evidence(self, id: Identifier, message_ids: Annotated[list[Identifier], Field(min_length=1)],
                           section_id: str | None = None, certainty: Literal["pinned", "inferred"] = "pinned",
                           ctx: Context = None, *, expected_revision: int | None = None,
                           expected_section_body_sha256: str | None = None):
        return self._attach(id, section_id, "bind", [message_ids, certainty], ctx,
                            expected_revision=expected_revision,
                            expected_section_body_sha256=expected_section_body_sha256)

    def ceyx_link_card(self, id: Identifier, section_id: str, card_name: str, reason: str = "",
                       ctx: Context = None, *, source: Literal["manual", "auto-p190"] = "manual",
                       expected_revision: int | None = None,
                       expected_section_body_sha256: str | None = None):
        payload = [card_name, reason]
        if source != "manual":
            payload.append(source)
        auto_revision = getattr(_request_meta(ctx), "p190Revision", None) if source != "manual" else None
        return self._attach(id, section_id, "link", payload, ctx,
                            expected_revision=expected_revision,
                            expected_section_body_sha256=expected_section_body_sha256,
                            auto_revision=auto_revision)

    def ceyx_skip_card(self, id: Identifier, section_id: str,
                       reason: Literal["no_card", "uncertain", "unrelated"], detail: str,
                       ctx: Context = None, *, expected_revision: int | None = None,
                       expected_section_body_sha256: str | None = None):
        return self._attach(id, section_id, "skip", [reason, detail], ctx,
                            expected_revision=expected_revision,
                            expected_section_body_sha256=expected_section_body_sha256)



def main():
    import argparse
    from mcp.server.fastmcp import FastMCP

    parser = argparse.ArgumentParser(description="Serve Ceyx write tools over stdio.")
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--cards", required=True, type=Path)
    options = parser.parse_args()

    def reject_unverified_messages(ids):
        raise ValueError("No message evidence source was configured")

    options.database.parent.mkdir(parents=True, exist_ok=True)
    CeyxStore(options.database).initialize()
    server = FastMCP("Ceyx")
    tools = CeyxTools(ExistingCeyxStore(options.database), options.cards,
                      reject_unverified_messages, owner=options.owner)
    tools.register(server)
    server.run()


if __name__ == "__main__":
    main()
