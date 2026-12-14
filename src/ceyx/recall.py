"""Ordered, switchable recall stages with independent keyword and vector lanes."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import time
import re
from difflib import SequenceMatcher
from .deadline import Deadline
from .index import cosine, rrf
from .gate import Gate, features
from .keyterm import KeytermGate

_FACT_MARKERS = re.compile(
    r"\d+(?:[./:-]\d+)*|\b(?:no|not|never|neither|nor|without)\b|n['’]t\b|[零〇一二两三四五六七八九十百千万亿]+(?=[年月日号万亿元])|不|没|未|无|别|勿|非"
)


@dataclass
class Options:
    near_duplicate_threshold: float = 0.97
    vector_min_score: float | None = None
    n: int = 50
    k: float = 60
    half_life_days: float = 30
    time_strength: float = 0.1
    max_items: int = 5
    max_chars: int = 1200
    timeout_seconds: float = 2
    scope: bool = True
    pre_tombstone: bool = True
    keyword: bool = True
    vector: bool = True
    dedup: bool = True
    fusion: bool = True
    time_weight: bool = True
    fetch: bool = True
    post_tombstone: bool = True
    parent_cap: bool = True
    budget: bool = True
    gate: Gate = field(default_factory=Gate)
    keyterm_gate: KeytermGate | None = None

    def __post_init__(self):
        if self.gate.enabled and not self.keyword:
            raise ValueError('BM25 gate requires keyword lane')
        if self.vector_min_score is not None and not -1 <= self.vector_min_score <= 1:
            raise ValueError('invalid vector minimum score')
        if not 0 <= self.near_duplicate_threshold <= 1:
            raise ValueError('invalid near duplicate threshold')
        if self.n < 0 or self.max_items < 0 or self.max_chars < 0 or self.k < 0 or self.half_life_days <= 0:
            raise ValueError("invalid recall limits")

class Recall:
    def __init__(self, store, adapters):
        self.store = store
        self.adapters = adapters
        self.encoder_deadline = Deadline()
        self.source_deadline = Deadline()
        self.semantic_deadline = Deadline()

    @staticmethod
    def _near_duplicate(a, b, threshold):
        matcher = SequenceMatcher(None,a,b,autojunk=False)
        return (matcher.real_quick_ratio() >= threshold and
                matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold)

    def query(self, text, options=None, namespaces=None, at=None, after_fetch=None, *,
              dense=None, rerank=None, semantic_timeout=2):
        o = options or Options()
        start = time.monotonic()
        debug = {'counts':{},'lanes':{},'scores':{},'timed_out':False,'source_errors':0}
        def checkpoint(stage, count):
            debug['counts'][stage] = count
            if time.monotonic() - start >= o.timeout_seconds:
                raise TimeoutError
        def optional_stage(name, function):
            nonlocal start
            began = time.monotonic()
            try:
                return self.semantic_deadline.call(function, began + semantic_timeout)
            except Exception:
                debug[name + '_fallback'] = True
                return None
            finally:
                start += time.monotonic() - began

        try:
            s = self.store
            items = {r['rowid']:dict(r) for r in s.db.execute("SELECT * FROM items")}
            items = {key:r for key,r in items.items() if (not o.scope or namespaces is None or r['ns'] in namespaces) and (not o.pre_tombstone or s.allowed(r))}
            if at is not None:
                cutoff = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
                items = {k:r for k,r in items.items() if (lambda d: d if d.tzinfo else d.replace(tzinfo=timezone.utc))(datetime.fromisoformat(r['date'])) < cutoff}
            checkpoint('1_eligible',len(items))
            for r in items.values():
                if o.keyword and r['tokenizer_version'] != s.tokenizer.version:
                    raise ValueError('index version mismatch: rebuild required')
            # Scope and tombstones are applied before lane top-N, so blocked
            # results cannot use up the candidate quota.
            lanes = []
            if o.keyword:
                tokens = list(dict.fromkeys(s.tokenizer.tokens(text)))
                expression = ' OR '.join('"'+t.replace('"','""')+'"' for t in tokens)
                hits = s.db.execute("SELECT rowid,bm25(keyword) AS score FROM keyword WHERE keyword MATCH ? ORDER BY score,rowid", (expression,)).fetchall() if expression else []
                lane = [(r['rowid'],-r['score']) for r in hits if r['rowid'] in items][:o.n]
                lanes.append([key for key,_ in lane])
                debug['lanes']['keyword'] = [{'key':key,'id':items[key]['id'],'rank':i,'score':score} for i,(key,score) in enumerate(lane,1)]
                if o.gate.enabled:
                    s1, f = features(s.db, tokens, lane)
                    reason = o.gate.reason(s1, f, bool(lane))
                    debug.update(gate_reason=reason, S1=s1, F=f)
                    checkpoint('gate', len(lane))
                    if reason and (reason != "no_hit" or (dense is None and not o.vector)):
                        debug['delivered'] = 0
                        return {'items': [], 'debug': debug}
            if o.vector and dense is None:
                q = self.encoder_deadline.call(lambda: s.embedder.encode([text]), start + o.timeout_seconds)[0]
                lane = []
                for key,r in items.items():
                    if r['embedder_version'] != s.embedder.version or r['tokenizer_version'] != s.tokenizer.version:
                        raise ValueError("index version mismatch: rebuild required")
                    lane.append((key,json.loads(r['vector'])))
                if lane and hasattr(s.embedder, 'similarities'):
                    values = s.embedder.similarities(q,[v for _,v in lane])
                    lane = [(pair[0],score) for pair,score in zip(lane,values)]
                else:
                    lane = [(key,cosine(q,v)) for key,v in lane]
                lane = sorted(lane,key=lambda x:(-x[1],x[0]))[:o.n]
                if o.vector_min_score is not None:
                    lane = [(key, score) for key, score in lane if score >= o.vector_min_score]
                lanes.append([key for key,_ in lane])
                debug['lanes']['vector'] = [{'key':key,'id':items[key]['id'],'rank':i,'score':score} for i,(key,score) in enumerate(lane,1)]
            if dense is not None and items and o.n:
                eligible = [(key, s.fragment_text(row)) for key, row in items.items()
                            if row['kind'] == 'impression_fragment']
                eligible = [(key, body) for key, body in eligible if body is not None]
                if eligible:
                    values = optional_stage('vector', lambda: dense([body for _, body in eligible]))
                    if values is not None:
                        lane = sorted(((key, score) for (key, _), score in zip(eligible, values)),
                                      key=lambda pair: (-pair[1], pair[0]))[:o.n]
                        if o.vector_min_score is not None:
                            lane = [(key, score) for key, score in lane if score >= o.vector_min_score]
                        lanes.append([key for key, _ in lane])
                        debug['lanes']['vector'] = [
                            dict(key=key, id=items[key]['id'], rank=i, score=score)
                            for i, (key, score) in enumerate(lane, 1)
                        ]
            checkpoint('2_lanes',sum(map(len,lanes)))
            union = [key for lane in lanes for key in lane]
            if o.dedup:
                union = list(dict.fromkeys(union))
            checkpoint('3_dedup',len(union))
            scores = rrf(lanes,o.k) if o.fusion else {key:1/(i+1) for i,key in reversed(list(enumerate(union)))}
            checkpoint('4_rrf',len(scores))
            current = at or datetime.now(timezone.utc)
            if current.tzinfo is None:
                current = current.replace(tzinfo=timezone.utc)
            weighted = dict(scores)
            if o.time_weight:
                for key in weighted:
                    date = datetime.fromisoformat(items[key]['date'])
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=timezone.utc)
                    age = max(0,(current-date).total_seconds()/86400)
                    weighted[key] *= 1 + o.time_strength * 2**(-age/o.half_life_days)
            ranked = sorted(union,key=lambda key:(-weighted[key],key))
            debug['scores'] = {str(key):{'id':items[key]['id'],'rrf':scores[key],'weighted':weighted[key]} for key in dict.fromkeys(ranked)}
            checkpoint('5_time',len(ranked))
            fetched = []
            # Batch source reads by namespace; no persistent text cache.
            sources = {}
            if o.fetch:
                for ns in {items[key]['ns'] for key in ranked if items[key]['kind']=='message'}:
                    try:
                        ids = [items[key]['id'] for key in ranked if items[key]['ns']==ns]
                        sources[ns] = self.source_deadline.call(lambda: self.adapters[ns].get_by_ids(ids), start + o.timeout_seconds)
                    except TimeoutError:
                        raise
                    except Exception:
                        debug['source_errors'] += 1
                        sources[ns] = {}
                    checkpoint('6_source_progress',len(sources))
                for key in ranked:
                    r = items[key]
                    if r['kind']=='message':
                        record = sources.get(r['ns'],{}).get(r['id'])
                        body = record.text if record and record.ns==r['ns'] and record.id==r['id'] else None
                    else:
                        body = s.fragment_text(r)
                    if body is not None:
                        fetched.append((r,body))
            checkpoint('6_fetch',len(fetched))
            if after_fetch:
                after_fetch()
            fetched = [(r,body) for r,body in fetched if not o.post_tombstone or s.allowed(r)]
            checkpoint('6_post_tombstone',len(fetched))
            debug['first_pass_ids'] = list(dict.fromkeys(
                row['parent_id'] if row['kind'] == 'impression_fragment' else row['id']
                for row, _ in fetched
            ))
            if rerank is not None and len(fetched) > 1 and not debug.get('vector_fallback'):
                order = optional_stage('rerank', lambda: rerank([body for _, body in fetched]))
                if order is not None:
                    fetched = [fetched[i] for i in order]
                    debug['reranked'] = True

            capped, parents = [],{}
            for r,body in fetched:
                if r['kind']=='impression_fragment':
                    parent = (r['ns'],r['parent_id'])
                    parents[parent] = parents.get(parent,0)+1
                    if o.parent_cap and parents[parent]>2:
                        continue
                capped.append((r,body))
            checkpoint('7_parent_cap',len(capped))
            unique = []
            normalized = []
            for r,body in capped:
                if o.budget and len(unique) >= o.max_items:
                    break
                norm = re.sub(r"\W+", "", body.casefold())
                markers = _FACT_MARKERS.findall(body.casefold())
                if norm and any(markers == old_markers and
                                self._near_duplicate(norm, old, o.near_duplicate_threshold)
                                for old, old_markers in normalized):
                    continue
                unique.append((r,body))
                normalized.append((norm, markers))
            capped = unique
            pack,chars = [],0
            for r,body in capped:
                if o.budget:
                    if len(pack)>=o.max_items or chars>=o.max_chars:
                        break
                    body = body[:o.max_chars-chars]
                entry = {'kind':r['kind'],'date':r['date'],'id':r['id'],'ns':r['ns'],'text':body}
                if r['kind']=='impression_fragment':
                    entry['source_note'] = 'AI 当时写的叙述'
                    entry['parent_id'] = r['parent_id']
                pack.append(entry)
                chars += len(body)
            checkpoint('8_budget',len(pack))
            if o.keyterm_gate is not None:
                # The gate sees full original fragments belonging to final Pack
                # entries, even when the delivery budget truncated their text.
                delivered = {(entry['ns'], entry['id']) for entry in pack}
                originals = [body for r, body in capped if (r['ns'], r['id']) in delivered]
                key_features = o.keyterm_gate.features(text, originals)
                reason = o.keyterm_gate.reason(key_features)
                debug['keyterm'] = key_features
                debug['keyterm_reason'] = reason
                checkpoint('keyterm_gate', len(pack))
                if reason:
                    pack = []
            debug['retrieved'] = len(ranked)
            debug['delivered'] = len(pack)
            return {'items':pack,'debug':debug}
        except TimeoutError:
            debug.update(timed_out=True,delivered=0)
            return {'items':[],'debug':debug}
