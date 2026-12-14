"""Project active scene revisions into the standalone recall index."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, time, timedelta

from .card_gate import FILLERS
from .date_recall import date_ranges
from .entity_gate import has_explicit_recall
from .gate import Gate
from .index import BigramTokenizer, split_spans
from .inject import Config, Pack, inject
from .privacy import classified_intimacy, raw_intimacy
from .recall import Options, Recall
from .runtime_sentence import STOP
from .scene_store import section_spans
from .semantic import Semantic
from .store import Store


METADATA_STOP = STOP | FILLERS | frozenset(
    "a an and at for from in is it of on or that this to with note notes log update general misc daily".split()
)


class IndexedScenes:
    def __init__(self, store, scenes, owner, semantic, interval=None):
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
        self.body_digests = {}
        self.interval = interval
        self.fragment_sections = {}
        self.selected_fragments = {}
        self.selected_text = {}

    def rebuild(self, start, end):
        # Rebuild in an ephemeral index so deleted and archived revisions cannot
        # survive across searches or owner changes.
        for entry in self.scenes.list_by_date(owner_id=self.owner, start=start, end=end):
            row = self.scenes.read(entry["id"], owner_id=self.owner,
                                   revision=entry["current_revision"])
            scene = row["revision"]
            if classified_intimacy(dict(scene, summary=scene["title"], quote=scene["body_md"])):
                continue
            title = scene["title"] or scene["day"]
            self.summaries[entry["id"]] = title
            self.dates[entry["id"]] = scene["day"]
            self.domains[entry["id"]] = scene["domain"]
            self.revisions[entry["id"]] = entry["current_revision"]
            ident = entry["id"]
            self.body_digests[ident] = scene["body_sha256"]
            body = scene["body_md"]
            spans = [(low, high, section) for (low, high, _, _), section in
                     zip(section_spans(body), row["sections"], strict=True)]
            fragment_sections = [
                [section for low, high, section in spans if low < end and start < high]
                for start, end in split_spans(body)
            ]
            revision = self.store.put_impression(
                ident, scene["day"], title, body, scene["cues"],
                extra_terms=self.metadata_terms([title, *scene["cues"]]),
                fragment_terms={
                    ordinal: self.metadata_terms(section["heading"] or "" for section in sections)
                    for ordinal, sections in enumerate(fragment_sections)
                },
            )
            for ordinal, sections in enumerate(fragment_sections):
                self.fragment_sections[f"{ident}:r{revision}:{ordinal}"] = sections

    def metadata_terms(self, values):
        terms = self.store.tokenizer.tokens(" ".join(values))
        return [term for term in dict.fromkeys(terms) if term not in METADATA_STOP and not term.isdigit()]

    def retrieve(self, query, now, candidates):
        today = now.date()
        if self.interval is not None:
            start, end = self.interval
            if start > today:
                return [], {}
            self.rebuild(start.isoformat(), min(end, today).isoformat())
        terms = [term for term in self.store.tokenizer.tokens(query) if term not in STOP]
        semantic = self.semantic
        scope = (str(self.scenes.path.resolve()), self.owner)

        def dense(documents):
            return semantic.similarities(query, documents, scope)

        def rerank(documents):
            return semantic.rerank(query, documents)

        # The scene list already applies the local calendar cutoff. The index
        # holds date-only rows, so use the end of the same UTC calendar day here.
        cutoff = (datetime.combine(today + timedelta(days=1), time.min)
                  if today < datetime.max.date() else None)
        result = self.recall.query(" ".join(terms), Options(
            vector=False, vector_min_score=0.3, time_weight=False, max_items=candidates, gate=Gate(abs_min=1e-7),
        ), at=cutoff, dense=dense if semantic.embedder else None,
            rerank=rerank if semantic.reranker else None, semantic_timeout=semantic.timeout)
        self.retrieval_debug = result["debug"]
        rows = []
        seen = set()
        for item in result["items"]:
            ident = item["parent_id"]
            if ident not in seen:
                self.selected_fragments[ident] = item["id"]
                self.selected_text[ident] = item["text"]
                rows.append(dict(id=ident, date=item["date"][:10], lane="diary",
                                 summary=self.summaries[ident], score=1.0,
                                 domain=self.domains[ident], quote=item["text"]))
                seen.add(ident)
        return rows, {}

    def bound_quotes(self, ident, query, now, resolve, denied):
        scene = self.scenes.read(ident, owner_id=self.owner,
                                 revision=self.revisions[ident], with_evidence=True)
        terms = set(self.store.tokenizer.tokens(query)) - STOP
        sections = self.fragment_sections[self.selected_fragments[ident]]
        if not sections:
            return []
        if len(sections) == 1:
            matched = sections[0]
        else:
            overlaps = [len(terms.intersection(self.store.tokenizer.tokens(
                " ".join([section["heading"] or "", section["summary"] or "", section["body_md"]])
            ))) for section in sections]
            best = max(overlaps)
            if best == 0 or overlaps.count(best) != 1:
                return []
            matched = sections[overlaps.index(best)]
        candidates = {}
        for binding in scene["evidence"]:
            mid, section = binding["message_id"], binding["section_id"]
            if (not mid or section != matched["section_id"] or mid in denied
                    or binding["certainty"] != "pinned"):
                continue
            # The deployment supplies owner-scoped, verified and active messages.
            message = resolve(self.owner, mid)
            if not message or message.get("safe") is False or message.get("variant_active") == 0:
                continue
            text = message["text"]
            if raw_intimacy(text) or not text or text.splitlines() != [text] or len(text) > 80:
                continue
            try:
                timestamp = message.get("timestamp")
                if timestamp and timestamp.endswith("Z"):
                    timestamp = timestamp[:-1] + "+00:00"
                stamp = datetime.fromisoformat(timestamp)
            except (TypeError, ValueError, AttributeError):
                continue
            if stamp.utcoffset() is None or stamp >= now:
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
                  semantic=None, tokenizer=None, top_k=2):
    with closing(Store(":memory:", tokenizer=BigramTokenizer() if tokenizer is None else tokenizer)) as store:
        today = now.date()
        interval, _ = date_ranges(query, today)
        backend = IndexedScenes(store, scenes, owner,
                                Semantic.from_env() if semantic is None else semantic,
                                interval or (datetime.min.date(), today))
        pack = inject(query, now, config=Config(
            backend=backend, card_gate=True, threshold=1.0, top_k=top_k, summary_only=True,
            intimacy_proactive_off=True,
        ), recent_messages=previous)
        items = [dict(item, summary=backend.summaries[item["id"]],
                      date=backend.dates[item["id"]], recall_day=today.isoformat(),
                      body_sha256=backend.body_digests[item["id"]],
                      text=backend.selected_text[item["id"]],
                      fragment_id=backend.selected_fragments[item["id"]]) for item in pack.items]
        pack.debug["first_pass_ids"] = backend.retrieval_debug.get("first_pass_ids", [])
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
