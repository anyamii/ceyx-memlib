"""Ceyx tools for an authenticated relay MCP server."""
import json
import sqlite3
from contextlib import closing
from datetime import date as calendar_date, datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
from ceyx.settings import TIMEZONE

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.tools import Tool
from mcp.types import TextContent
from pydantic import Field

from ceyx.scene_store import CeyxStore, OperationConflict, RevisionConflict, encode, log_change
import re


DATE_PATTERN = re.compile(r"(?<!\d)(20\d\d)[年./-](\d{1,2})[月./-](\d{1,2})(?!\d)")


def title_day(title):
    for match in DATE_PATTERN.finditer(title or ""):
        try:
            return calendar_date(*map(int, match.groups())).isoformat()
        except ValueError:
            pass
    return None

Status = Literal["active", "archived", "deleted"]
Identifier = str | int
REVISION_GUARD = "可传入读取时的修订号，与更新时间一并校验。"
ATTACH_REVISION_GUARD = "传入读取时的修订号。省略仅适用于初始修订 1。"
ExpectedRevision = Annotated[int | None, Field(description=REVISION_GUARD)]
AttachmentRevision = Annotated[int | None, Field(description=ATTACH_REVISION_GUARD)]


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


def operation(ctx: Context):
    try:
        meta = ctx.request_context.meta if ctx is not None else None
    except ValueError:
        meta = None
    value = getattr(meta, "toolUseId", None) or getattr(meta, "toolUseID", None)
    if isinstance(value, str) and value:
        return {"operation_id": value}
    return {}


class CeyxTools:
    def __init__(self, store, threads, check_messages, *, owner_id="example-owner"):
        self.store = store
        self.owner_id = owner_id
        self.threads = Path(threads)
        self.check_messages = check_messages

    def register(self, server):
        registry = []
        for fn, description in (
            (self.ceyx_write_scene, "创建 Ceyx 日印象"),
            (self.ceyx_edit_scene, "按更新时间编辑 Ceyx 日印象。 " + REVISION_GUARD),
            (self.ceyx_read, "读取 Ceyx 日印象或历史修订"),
            (self.ceyx_list, "按日期和状态列出 Ceyx 日印象"),
            (self.ceyx_set_status, "按更新时间设置 Ceyx 日印象状态。 " + REVISION_GUARD),
            (self.ceyx_bind_evidence, "为 Ceyx 日印象绑定原话。 " + ATTACH_REVISION_GUARD),
            (self.ceyx_link_card, "为 Ceyx 日印象的一节挂线卡。 " + ATTACH_REVISION_GUARD),
            (self.ceyx_skip_card, "记录 Ceyx 日印象的一节未挂卡的原因。 " + ATTACH_REVISION_GUARD),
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

    def _view(self, id, revision=None, with_evidence=False, updated_at=None, *, full=False):
        row = self.store.read(id, owner_id=self.owner_id, revision=revision, with_evidence=with_evidence)
        version = row.pop("revision")
        sections = row.pop("sections")
        fields = ("day", "title", "domain", "status", "body_md", "cues") if full else (
            "day", "title", "domain", "status",
        )
        result = {key: version[key] for key in fields}
        result.update(id=row["id"], revision=version["revision"],
                      sections=[{key: section[key] for key in ("section_id", "heading", "summary")}
                                for section in sections])
        if revision is None or updated_at is not None:
            result["updated_at"] = updated_at or row["updated_at"]
        if with_evidence:
            result["evidence"] = row["evidence"]
        return result

    def _mutation_view(self, row):
        return self._view(row["id"], row["current_revision"], updated_at=row["updated_at"])

    def ceyx_write_scene(self, content: str, cues: list[str], date: str | None = None,
                         title: str | None = None, domain: str = "general", ctx: Context = None):
        return self._call(lambda: self._mutation_view(self.store.write(
            owner_id=self.owner_id, body_md=content, cues=cues, title=title, domain=domain, actor=self.owner_id,
            day=date if date is not None else title_day(title) or datetime.now(TIMEZONE).date().isoformat(),
            **operation(ctx),
        )))

    def ceyx_edit_scene(self, id: Identifier, expected_updated_at: str, content: str | None = None,
                        title: str | None = None, cues: list[str] | None = None, date: str | None = None,
                        ctx: Context = None, expected_revision: ExpectedRevision = None):
        changes = {key: value for key, value in dict(body_md=content, title=title, cues=cues, day=date).items()
                   if value is not None}
        return self._call(lambda: self._mutation_view(self.store.edit(
            id, owner_id=self.owner_id, expected_updated_at=expected_updated_at, actor=self.owner_id,
            expected_revision=expected_revision, **operation(ctx), **changes,
        )))

    def ceyx_read(self, id: Identifier, revision: int | None = None, with_evidence: bool = False):
        return self._call(lambda: self._view(id, revision, with_evidence, full=True))

    def ceyx_list(self, from_: Annotated[str, Field(validation_alias="from")], to: str,
                  status: Literal["active", "archived", "deleted", "superseded"] = "active"):
        return self._call(lambda: [
            self._mutation_view(row)
            for row in self.store.list_by_date(owner_id=self.owner_id, start=from_, end=to, status=status)
        ])

    def ceyx_set_status(self, id: Identifier, expected_updated_at: str, status: Status,
                        ctx: Context = None, expected_revision: ExpectedRevision = None):
        return self._call(lambda: self._mutation_view(self.store.set_status(
            id, owner_id=self.owner_id, expected_updated_at=expected_updated_at, status=status, actor=self.owner_id,
            expected_revision=expected_revision, **operation(ctx),
        )))

    def _card_exists(self, name):
        for path in self.threads.glob("*.md"):
            if path.name == "README.md" or not path.is_file():
                continue
            with path.open(encoding="utf-8") as card:
                if card.readline().strip() != "---":
                    continue
                for line in card:
                    if line.strip() == "---":
                        break
                    if line.startswith("name:"):
                        try:
                            if json.loads(line.partition(":")[2]) == name:
                                return True
                        except ValueError:
                            pass
        return False

    def _attach(self, id, section_id, action, payload, ctx, expected_revision):
        def apply(db):
            row = self.store._get(db, self.owner_id, id)
            if row["current_revision"] != (1 if expected_revision is None else expected_revision):
                raise RevisionConflict(row)
            if row["status"] == "deleted":
                raise ValueError("场景已删除")
            keys = (row["id"], row["current_revision"], section_id)
            if section_id is not None and not db.execute(
                "SELECT 1 FROM sections WHERE impression_id=? AND revision=? AND section_id=?", keys,
            ).fetchone():
                raise ValueError("section_id 不在当前修订中")
            now = datetime.now(timezone.utc).isoformat()
            if action == "bind":
                message_ids, certainty = payload
                self.check_messages(message_ids)
                evidence_keys = keys if section_id is not None else (row["id"], None, None)
                db.executemany("INSERT INTO evidence VALUES (?,?,?,?,?,?,'manual',1,?,'{}')", [
                    (uuid4().hex, *evidence_keys, message_id, certainty, now)
                    for message_id in dict.fromkeys(map(str, message_ids))
                ])
            elif action == "link":
                card, reason = payload
                if not self._card_exists(card):
                    raise ValueError("线卡不存在")
                db.execute("INSERT INTO card_links VALUES (?,?,?,?,?,'related','manual',?,?,1,?,?)",
                           (uuid4().hex, *keys, card, self.owner_id, reason, now, now))
            else:
                reason, detail = payload
                db.execute("INSERT INTO card_link_skips VALUES (?,?,?,?,?,?,?,?)",
                           (uuid4().hex, *keys, reason, detail, self.owner_id, now))
            log_change(db, row["id"], row["current_revision"], row["status"], now)
            return row

        request = [action, id, section_id, payload]
        if expected_revision is not None:
            request.append(expected_revision)
        return self._call(lambda: self._mutation_view(self.store._mutate(
            self.owner_id, operation(ctx).get("operation_id"), request, apply,
        )))

    def ceyx_bind_evidence(self, id: Identifier, message_ids: Annotated[list[Identifier], Field(min_length=1)],
                           section_id: str | None = None, certainty: Literal["pinned", "inferred"] = "pinned",
                           ctx: Context = None, expected_revision: AttachmentRevision = None):
        return self._attach(id, section_id, "bind", [message_ids, certainty], ctx, expected_revision)

    def ceyx_link_card(self, id: Identifier, section_id: str, card_name: str, reason: str,
                       ctx: Context = None, expected_revision: AttachmentRevision = None):
        return self._attach(id, section_id, "link", [card_name, reason], ctx, expected_revision)

    def ceyx_skip_card(self, id: Identifier, section_id: str,
                       reason: Literal["no_card", "uncertain", "unrelated"], detail: str,
                       ctx: Context = None, expected_revision: AttachmentRevision = None):
        return self._attach(id, section_id, "skip", [reason, detail], ctx, expected_revision)


def main():
    import argparse
    from mcp.server.fastmcp import FastMCP

    parser = argparse.ArgumentParser(epilog=(
        "To bind evidence, register CeyxTools with an owner-scoped message verifier. "
        "The standalone server rejects evidence bindings."
    ))
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--cards", required=True, type=Path)
    options = parser.parse_args()
    server = FastMCP("Ceyx")

    def reject_unverified_messages(ids):
        raise ValueError("No message evidence source was configured")

    tools = CeyxTools(ExistingCeyxStore(options.database), options.cards,
                      reject_unverified_messages, owner_id=options.owner)
    tools.register(server)
    server.run()
