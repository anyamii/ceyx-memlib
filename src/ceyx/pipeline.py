"""Project active scene revisions into the standalone recall index."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime

from .date_recall import date_ranges
from .entity_gate import has_explicit_recall
from .gate import Gate
from .index import EnglishTokenizer
from .inject import Config, Pack, inject
from .privacy import raw_intimacy
from .recall import Options, Recall
from .runtime_sentence import STOP
from .semantic import Semantic
from .store import Store


class IndexedScenes:
    def __init__(self, store, scenes, owner, semantic):
        self.store = store
        self.scenes = scenes
        self.owner = owner
        self.semantic = semantic
        self.retrieval_debug = {}
        self.recall = Recall(store, {})
        self.summaries = {}
        self.dates = {}
        self.domains = {}
        self.revisions = {}

    def rebuild(self, start, end):
        # Rebuild in an ephemeral index so deleted and archived revisions cannot
        # survive across searches or owner changes.
        for entry in self.scenes.list_by_date(owner_id=self.owner, start=start, end=end):
            scene = self.scenes.read(entry["id"], owner_id=self.owner,
                                     revision=entry["current_revision"])["revision"]
            if scene["domain"] == "intimacy":
                continue
            title = scene["title"] or scene["day"]
            self.summaries[entry["id"]] = title
            self.dates[entry["id"]] = scene["day"]
            self.domains[entry["id"]] = scene["domain"]
            self.revisions[entry["id"]] = entry["current_revision"]
            self.store.put_impression(entry["id"], scene["day"], title,
                                      scene["body_md"], scene["cues"])

    def retrieve(self, query, now, candidates):
        terms = [term for term in self.store.tokenizer.tokens(query) if term not in STOP]
        semantic = self.semantic
        scope = (str(self.scenes.path.resolve()), self.owner)

        def dense(documents):
            return semantic.similarities(query, documents, scope)

        def rerank(documents):
            return semantic.rerank(query, documents)

        result = self.recall.query(" ".join(terms), Options(
            vector=False, time_weight=False, max_items=candidates, gate=Gate(abs_min=1e-7),
        ), at=now, dense=dense if semantic.embedder else None,
            rerank=rerank if semantic.reranker else None, semantic_timeout=semantic.timeout)
        self.retrieval_debug = result["debug"]
        rows = []
        seen = set()
        for item in result["items"]:
            ident = item["parent_id"]
            if ident not in seen:
                rows.append(dict(id=ident, date=item["date"][:10], lane="diary",
                                 summary=self.summaries[ident], score=1.0,
                                 domain=self.domains[ident], quote=item["text"]))
                seen.add(ident)
        return rows, {}

    def bound_quotes(self, ident, query, now, resolve, denied):
        scene = self.scenes.read(ident, owner_id=self.owner,
                                 revision=self.revisions[ident], with_evidence=True)
        terms = set(self.store.tokenizer.tokens(query)) - STOP
        candidates = {}
        for binding in scene["evidence"]:
            mid, section = binding["message_id"], binding["section_id"]
            if not mid or not section or mid in denied or binding["certainty"] != "pinned":
                continue
            # The deployment supplies owner-scoped, verified and active messages.
            message = resolve(self.owner, mid)
            if not message or message.get("safe") is False or message.get("variant_active") == 0:
                continue
            text = message["text"]
            if raw_intimacy(text) or not text or text.splitlines() != [text] or len(text) > 80:
                continue
            stamp = datetime.fromisoformat(message["timestamp"])
            if stamp >= now:
                continue
            overlap = terms.intersection(self.store.tokenizer.tokens(text))
            if overlap:
                candidates.setdefault(mid, (len(overlap), stamp, dict(
                    message_id=mid, section_id=section, text=text,
                    date=stamp.astimezone(now.tzinfo).date().isoformat(),
                    rel_time=message.get("rel_time", "earlier"), speaker=message["speaker"],
                    health_flag=message.get("health_flag") is True,
                )))
        ranked = sorted(candidates.values(), key=lambda row: row[:2], reverse=True)
        unique = {}
        for _, _, quote in ranked:
            unique.setdefault(quote["text"], quote)
        return list(unique.values())[:2]


def recall_scenes(scenes, owner, query, now, *, resolve_quote=None, previous=(), denied=(),
                  semantic=None):
    with closing(Store(":memory:", tokenizer=EnglishTokenizer())) as store:
        backend = IndexedScenes(store, scenes, owner,
                                Semantic.from_env() if semantic is None else semantic)
        today = now.date()
        interval, _ = date_ranges(query, today)
        start, end = interval or (datetime.min.date(), today)
        if start <= today:
            backend.rebuild(start.isoformat(), min(end, today).isoformat())
        pack = inject(query, now, config=Config(
            backend=backend, card_gate=True, threshold=1.0, top_k=2, summary_only=True,
        ), recent_messages=previous)
        items = [dict(item, summary=backend.summaries[item["id"]],
                      date=backend.dates[item["id"]]) for item in pack.items]
        quote_allowed = has_explicit_recall(query) or not any(
            raw_intimacy(text, narrow=True) for text in (query, *previous)
        )
        if resolve_quote is not None and quote_allowed:
            denied = frozenset(denied)
            for item in items:
                item["bound_quotes"] = backend.bound_quotes(
                    item["id"], query, now, resolve_quote, denied,
                )
        if backend.semantic.embedder or backend.semantic.reranker:
            pack.debug["semantic"] = {
                "vector_used": "vector" in backend.retrieval_debug.get("lanes", {}),
                "vector_fallback": backend.retrieval_debug.get("vector_fallback", False),
                "reranked": backend.retrieval_debug.get("reranked", False),
                "rerank_fallback": backend.retrieval_debug.get("rerank_fallback", False),
            }
        return PackResult(pack, items)


@dataclass
class PackResult:
    pack: Pack
    items: list[dict]
