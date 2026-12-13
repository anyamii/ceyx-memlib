"""P22 local injection. Scores are logits, never probabilities; default is closed.

Model initialization is outside per-turn timings. Reuse Config/backend between turns.
The snapshot backend currently retains P15's yesterday-before eligibility policy.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import math
import re
import time

from ceyx.settings import TIMEZONE
from ceyx.privacy import classified_intimacy, intimate_text, is_intimate
from ceyx.explicit_recall import SCHEDULED, focused_query
from ceyx.recency import has_recency_intent, newest_within_topics
from ceyx.thread_correction import ThreadCorrection
from ceyx import card_gate, date_recall, runtime_sentence
from ceyx.raw_sentence_trigger import RawSentenceTrigger, recall_query_v3
from ceyx.rank_funnel import RankFunnel, THIRD_MAX_GAP, duplicate, reviewed_candidate

@dataclass
class Config:
    threshold: float = math.inf  # No calibrated v0 yet: fail closed.
    top_k: int = 1
    summary_only: bool = False
    exclude_sensitive: bool = True
    budget: int = 1200
    candidates: int = 10
    rerank_profile: str = "fast"  # legacy: fp32, uncut top50
    backend: object = field(default=None, repr=False)
    recency: bool = False
    thread_correction: ThreadCorrection | None = None
    runtime_sentence: bool | None = None
    summary_sentence: bool = False
    rank_funnel: RankFunnel | None = None
    summary_budget_300: bool = False
    sameday_raw: bool = False
    raw_shadow_policy: object = field(default=None, repr=False)
    raw_shadow_deliver: bool = False
    raw_sentence_lane: bool = False
    raw_sentence_trigger: RawSentenceTrigger | None = None
    raw_entity_trigger: bool = False
    raw_top_k: int | None = None
    raw_min_rrf: float | None = None
    raw_unit_index: object = field(default=None, repr=False)
    source_labels: bool = False
    raw_privacy_ids: frozenset[str] | None = field(default=None, repr=False)
    raw_require_anchor: bool = False
    raw_anchor_min_dot: float | None = None
    card_gate: bool = False
    explicit_recall: bool = False
    rerank_budget_seconds: float | None = None
    entity_gate: object = None
    intimacy_proactive_off: bool = False

@dataclass
class Pack:
    text: str
    items: list
    timings_ms: dict
    policy_calibrated: bool = False
    debug: dict = field(default_factory=dict)


def debug_rows(rows, removed=None):
    return [dict(id=r['id'], type=r.get('lane', 'diary'), date=r['date'],
                 score=float(r['score']), summary=(r.get('summary') or '')[:30],
                 removed_by=(removed or {}).get(str(r['id']))) for r in [r for r in rows if not is_intimate(r) and not r.get('intimacy_summary_only')][:5]]


def filter_pool(rows, window, dates, *, sentence_limit=0, exclude_sensitive=True, reviewed_sentences=frozenset(), entity_policy=False, intimacy_proactive_off=False, explicit_recall=False):
    stage_started = time.perf_counter()
    removed = {}
    subtraction, intimacy = [], []
    for r in rows:
        raw = r.get('lane') in ('user', 'assistant', 'raw')
        if ((raw and {str(i) for i in r.get('message_ids', [])} & window)
                or (not raw and dates and dates[0] <= r['date'] <= dates[-1])):
            removed[str(r['id'])] = 'subtraction'
        else:
            subtraction.append(r)
    subtraction_ms = (time.perf_counter() - stage_started) * 1000
    stage_started = time.perf_counter()
    for r in subtraction:
        intimate = classified_intimacy(r)
        if intimacy_proactive_off and intimate:
            removed[str(r['id'])] = 'intimacy_proactive_off'
            continue
        if entity_policy and intimate:
            if r.get('lane') != 'diary' or r.get('access_denied') or r.get('story'):
                removed[str(r['id'])] = 'intimacy'
                continue
            r = dict(r, intimacy_summary_only=True)
        elif is_intimate(r):
            reviewed = reviewed_candidate(r, reviewed_sentences) if reviewed_sentences else None
            if reviewed is None or classified_intimacy(reviewed):
                removed[str(r['id'])] = 'intimacy'
                continue
            r = reviewed
        elif intimate:
            removed[str(r["id"])] = "intimacy"
            continue
        intimacy.append(r)
    intimacy_ms = (time.perf_counter() - stage_started) * 1000
    retained = []
    missing_summary_removed = 0
    for row in intimacy:
        if row.get('intimacy_summary_only') or not runtime_sentence.pending(row):
            retained.append(row)
        elif sentence_limit and runtime_sentence.allowed(
                row, exclude_sensitive, include_diary=explicit_recall):
            retained.append(row)
            sentence_limit -= 1
        else:
            missing_summary_removed += 1
            if entity_policy:
                removed[str(row['id'])] = 'missing_summary'
    intimacy = retained
    return intimacy, dict(stage_timings_ms=dict(subtraction=subtraction_ms, intimacy=intimacy_ms), retrieval=debug_rows(rows, removed),
                         subtraction=debug_rows(subtraction, removed),
                         intimacy=debug_rows(intimacy),
                         removed=removed,
                         candidate_counts=dict(retrieval=len(rows), subtraction=len(subtraction), intimacy=len(intimacy)),
                         missing_summary_removed=missing_summary_removed,
                         intimacy_removed=sum(v == 'intimacy' for v in removed.values()))


# Character budgets are mirrored by relay; token budgets are authoritative here.
SUMMARY_SENTENCE_CHARS = 120  # Includes the leading newline.
P55_BUDGET = 300
P55_SENTENCES = 3
P56_THRESHOLD = -7
P56_SENTENCES = 2
CURRENT_CHARS = 2048
PREVIOUS_CHARS = {'assistant': 64, 'user': 128}

def retrieval_query(query, previous_messages, *, rerank=False):
    current = query[:CURRENT_CHARS]
    cap = 2304 if not rerank else 2240
    parts = [current]
    for m in (previous_messages or [])[-3:]:
        limit = (32 if m.get('role') == 'assistant' else 64) if rerank else PREVIOUS_CHARS.get(m.get('role'), 64)
        text = m['text'][:limit][:max(0, cap - len('\n'.join(parts)) - 1)]
        if text:
            parts.append(text)
    return '\n'.join(parts)


def token_prefix(text, tokenizer, limit):
    # Slice the original string at token offsets; never decode/rewrite current text.
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded['input_ids']) <= limit:
        return text
    return text[:encoded['offset_mapping'][limit - 1][1]]


def inject(query, now, window_message_ids=None, config=None, previous_messages=None, window_dates=None,
           *, recent_messages=None, lifecycle=None):
    entered = time.perf_counter()
    if lifecycle is not None:
        lifecycle['inject_entered_at'] = datetime.now(TIMEZONE).isoformat()
    config = config or Config()
    if config.top_k not in (1, 2) or not 0 < config.budget <= 1200 or config.candidates < 1:
        raise ValueError('top_k must be 1/2, budget 1..1200, candidates positive')
    if math.isnan(config.threshold):
        raise ValueError('NaN threshold')
    if not isinstance(now, datetime):
        now = datetime.fromisoformat(now)
    if now.tzinfo is None:
        raise ValueError('now must include timezone')
    if config.backend is None:
        config.backend = SnapshotBackend(config.rerank_profile)
    start = time.perf_counter()
    degraded = False
    current = query
    date_interval = None
    query = retrieval_query(current, previous_messages)
    rerank_query = retrieval_query(current, previous_messages, rerank=True)
    focus = focused_query(current, previous_messages) if config.explicit_recall else None
    if focus:
        query = rerank_query = focus[:CURRENT_CHARS]
    metrics = dict(retrieval_chars=len(query), rerank_chars=len(rerank_query),
                   previous_count=len((previous_messages or [])[-3:]))
    window = {str(i) for i in (window_message_ids or [])}
    dates = sorted(window_dates or [])
    backend = config.backend
    funnel = config.rank_funnel
    if funnel is not None:
        if (not isinstance(backend, SnapshotBackend) or not hasattr(backend.engine, "sentence_neighbors")
                or backend.profile != 'fast' or config.top_k != 2 or not config.summary_only
                or config.thread_correction is not None):
            raise ValueError('P50 requires fast P42 offline replay with summary-only top2')
    expanded_selection = funnel is not None and (funnel.close_third or funnel.deduplicate)
    sentence_enabled = (isinstance(backend, SnapshotBackend)
                        and hasattr(backend.engine, 'sentence_neighbors')
                        and config.runtime_sentence is True)

    if config.summary_budget_300 and (
            not sentence_enabled or not config.summary_sentence or not config.summary_only
            or funnel is not None or config.thread_correction is not None):
        raise ValueError('P55 requires offline summary-only replay with P48 and P49')

    if config.sameday_raw and (
            not config.summary_budget_300 or not sentence_enabled
            or not hasattr(backend.engine, 'sameday_choices')):
        raise ValueError('P56 requires P55 offline replay with same-day chat')

    if config.raw_sentence_lane and (
            not config.summary_budget_300 or config.sameday_raw
            or getattr(backend, 'raw_sentence_index', None) is None):
        raise ValueError('P57 requires P55, P56 disabled, and a loaded sentence index')

    def sentence_scores(query, texts):
        if degraded:
            # No sentence passes the semantic threshold without a model score.
            return []
        return backend.semantic_scores(token_prefix(query, backend.tokenizer, 256), texts)

    def neighbors(ident, message):
        return backend.engine.sentence_neighbors(
            ident, message, window, backend.candidate, config.exclude_sensitive)

    def extract_sentence(ident, row):
        source = backend.engine.by[ident]
        if focus and row['lane'] == 'diary':
            if is_intimate(row) or intimate_text(source['text']):
                return None
            excerpt = runtime_sentence.extract_diary(focus, source, sentence_scores, config.threshold)
            if excerpt:
                return f"{row['date']} {excerpt}", excerpt
            return None
        return runtime_sentence.extract(
            focus or current[:CURRENT_CHARS], row, source.get('evidence_messages', source.get('messages', [])),
            sentence_scores,
            lambda message: neighbors(ident, message),
            config.threshold,
        )

    if getattr(backend, 'date_recall_floor', False):

        date_interval, secondary = date_recall.date_ranges(
            current, now.astimezone(TIMEZONE).date(), getattr(backend, 'date_anchors', None))
    if focus and SCHEDULED.search(focus):
        date_interval = None
    blocked = None
    gate_ms = None
    if config.card_gate:
        started = time.perf_counter()
        recent = recent_messages if recent_messages is not None else [
            message['text'] for message in previous_messages or ()]
        blocked = card_gate.block_reason(current, recent)
        if blocked == 'short' and (date_interval or focus):
            blocked = None
        if blocked == 'short' and config.entity_gate and config.entity_gate.named_entities(card_gate.clean(current)):
            blocked = None
        gate_ms = (time.perf_counter() - started) * 1000
    entity_turn = config.entity_gate.turn(current, previous_messages) if config.entity_gate and not blocked else None
    pool_options = {}
    if config.intimacy_proactive_off and not blocked:
        from ceyx.entity_gate import has_explicit_recall

        if not (entity_turn.explicit if entity_turn is not None else has_explicit_recall(current)):
            pool_options['intimacy_proactive_off'] = True
    if blocked:
        rows, timings = [], {}
        _, debug = filter_pool(rows, window, dates)
    elif isinstance(backend, SnapshotBackend):
        options = dict(sentence_limit=runtime_sentence.MAX_CANDIDATES,
                       exclude_sensitive=config.exclude_sensitive) if sentence_enabled else {}
        options.update(pool_options, date_query=current)
        if focus:
            options['explicit_recall'] = True
        if date_interval:
            options['date_intervals'] = date_interval, secondary
        if funnel is not None:
            options['rank_funnel'] = funnel
        if entity_turn is not None:
            options['entity_turn'] = entity_turn
        if config.rerank_budget_seconds is not None:
            options['rerank_deadline'] = entered + config.rerank_budget_seconds
        rows, timings = backend.retrieve(query, now, config.candidates, window, dates,
                                         rerank_query=rerank_query, **options)
        metrics.update(config.backend.query_metrics)
        debug = config.backend.last_debug
        degraded = debug.get('degraded') == 'rerank_timeout'
    else:
        rows, timings = config.backend.retrieve(query, now, config.candidates)
        rows, debug = filter_pool(rows, window, dates, entity_policy=entity_turn is not None, **pool_options)
        if entity_turn is not None:
            rows = entity_turn.filter(rows, debug['removed'])
    if gate_ms is not None:
        timings['card_gate'] = gate_ms
        debug['card_gate'] = blocked or 'search'
    if lifecycle is not None:
        selection_started = time.perf_counter()
    if entity_turn is not None and not degraded:
        entity_turn.scores.update((str(row['id']), float(row['score'])) for row in rows)
    if focus:
        debug['explicit_recall'] = True
    debug['query_metrics'] = metrics
    debug.setdefault('rerank', debug_rows(rows))
    if config.recency and not degraded:
        metrics['recency'] = has_recency_intent(current, previous_messages)
        if metrics['recency'] and isinstance(config.backend, SnapshotBackend):
            def eligible_for_recency(row):
                return (row['score'] >= config.threshold
                        and not (config.exclude_sensitive and (row.get('sensitive') or row.get('story'))))

            rows = newest_within_topics(rows, config.backend.engine, eligible_for_recency)
    selected, blocks = [], []
    correction = config.thread_correction
    corrected = False
    final_rows = []
    assistants = 0
    proactive = entity_turn is not None and not entity_turn.explicit
    if proactive:
        rows = entity_turn.order(rows, degraded)
    # Window/intimacy exclusions already ran on the retrieved pool; retain v0 quotas.
    head = []
    summarized = 0
    for row in rows:
        if sentence_enabled and runtime_sentence.pending(row):
            head.append(row)
            continue
        if row.get('lane') == 'assistant':
            if assistants:
                debug['removed'][str(row['id'])] = 'assistant_quota'
                continue
            assistants += 1
        head.append(row)
        summarized += 1
        if summarized == 5:
            break
    for row in rows:
        if row not in head:
            debug['removed'].setdefault(str(row['id']), 'top5')
    # Preserve the existing two-policy-entry cap before budget skips.
    eligible_head = []
    policy_slots = 0
    third_only = set()
    for row in head:
        if config.exclude_sensitive and (row.get('story') or (row.get('sensitive') and not row.get('intimacy_summary_only'))):
            debug['removed'][str(row['id'])] = 'sensitive_or_story'
        elif sentence_enabled and runtime_sentence.pending(row):
            eligible_head.append(row)
        elif policy_slots >= 2:
            if expanded_selection:
                eligible_head.append(row)
                if not funnel.deduplicate:
                    third_only.add(row['id'])
            else:
                debug['removed'][str(row['id'])] = 'policy_top2'
        else:
            eligible_head.append(row)
            policy_slots += 1
    head = eligible_head
    selection_budget = config.budget
    if config.summary_budget_300:
        selection_budget = min(selection_budget, P55_BUDGET)
    # RRF scores on the fallback path have no logit calibration.
    minimum = config.threshold if not degraded or config.threshold == math.inf else 0
    for row in head:
        if proactive:
            match = entity_turn.matches[str(row['id'])]
            if not match['current'] and (degraded or row['score'] < 0):
                debug['removed'][str(row['id'])] = 'weak_context'
                continue
            if not degraded and row['score'] < entity_turn.score_floor:
                debug['removed'][str(row['id'])] = 'proactive_score_threshold'
                continue
        if {str(i) for i in row.get('message_ids', [])} & window:
            continue
        if row['score'] < minimum:
            debug['removed'][str(row['id'])] = 'score_threshold'
            continue
        if config.exclude_sensitive and (row.get('story') or (row.get('sensitive') and not row.get('intimacy_summary_only'))):
            continue
        if sentence_enabled and row.get('lane') == 'assistant' and any(
                item['lane'] == 'assistant' for item in selected):
            debug['removed'][str(row['id'])] = 'assistant_quota'
            continue
        if expanded_selection:
            if row['id'] in third_only and len(selected) < 2:
                continue
            if len(selected) == 2 and abs(row['score'] - selected[1]['score']) > THIRD_MAX_GAP:
                debug['removed'][str(row['id'])] = 'third_score_gap'
                continue
            if (funnel.deduplicate or len(selected) == 2) and any(
                    duplicate(row, prior, backend.engine.by) for prior in final_rows):
                debug['removed'][str(row['id'])] = 'duplicate'
                continue
        sentence = None
        original_id = row['id']
        if correction and any(item['id'] == original_id for item in selected):
            continue
        state = correction.current_for(row, current, now) if correction else None
        if state is not None:
            debug['removed'][str(original_id)] = 'thread_superseded'
            if corrected or any(item['id'] == state.evidence_id for item in selected):
                continue
            replacement = correction.replacement(state, row, current)
            if replacement is None:
                continue
            row, block = replacement
            eligible, replacement_debug = filter_pool([row], window, dates, **pool_options)
            if replacement_debug['removed'].get(str(row['id'])) == 'intimacy_proactive_off':
                debug['removed'][str(row['id'])] = 'intimacy_proactive_off'
            if (not eligible
                    or {str(i) for i in row.get('message_ids', [])} & window
                    or (config.exclude_sensitive and (row.get('sensitive') or row.get('story')))):
                continue
        elif row.get('intimacy_summary_only'):
            block = f"{row['date']} 敏感内容已封存"
        elif sentence_enabled and runtime_sentence.pending(row):
            excerpt = extract_sentence(original_id, row)
            if excerpt is None:
                debug['removed'][str(original_id)] = 'sentence_abstained'
                continue
            block, sentence = excerpt
        else:
            summary = row.get('summary', '').strip()
            if not summary:  # Missing summaries are pending, never fabricated.
                debug['removed'][str(original_id)] = 'missing_summary'
                continue
            block = f"{row['date']} {summary}"
            if not config.summary_only:
                quote = row.get('quote', '')
                if not quote:
                    debug['removed'][str(original_id)] = 'missing_quote'
                    continue
                block += '\n' + quote
        assembled = '\n\n'.join(blocks + [block])
        if len(assembled) > selection_budget or (
                correction and correction.count_tokens(assembled) > correction.token_budget):
            debug['removed'][str(original_id)] = 'budget'
            continue
        blocks.append(block)
        final_rows.append(row)
        corrected |= state is not None
        reason = ('thread_correction' if state is not None else
                  'intimacy_body_stripped' if row.get('intimacy_summary_only') else
                  'runtime_sentence' if sentence is not None else
                  'summary_only' if config.summary_only else 'summary_and_exact_quote')
        selected.append(dict(id=row['id'], message_ids=row.get('message_ids', []),
                             score=row['score'], lane=row.get('lane'),
                             reason=['first_pass_top5' if degraded else 'reranked_top5',
                                     'assistant_quota_1', 'outside_window',
                                     'first_pass_score' if degraded else 'score_threshold', reason],
                             summary_method=row.get('summary_method', 'P16')))
        if row.get('intimacy_summary_only'):
            selected[-1]['summary'] = '敏感内容已封存'
            debug['removed'][str(original_id)] = 'intimacy_body_stripped'
        if sentence is not None:
            selected[-1]['sentence'] = sentence
            if focus and row['lane'] == 'diary':
                selected[-1]['recall_excerpt'] = sentence
        if row.get('summary_method') == 'P50_reviewed':
            selected[-1]['reviewed_summary'] = row['summary']
        if len(selected) == (1 if proactive else config.top_k + int(funnel is not None and funnel.close_third)):
            if proactive:
                for other in head:
                    if other['id'] != row['id']:
                        debug['removed'].setdefault(str(other['id']), 'proactive_cap')
            break
    if date_interval and not any(
            date_interval[0].isoformat() <= row['date'] <= date_interval[1].isoformat()
            for row in final_rows):
        limit = min(config.budget, P55_BUDGET) if config.summary_budget_300 else config.budget
        privacy_denied = getattr(getattr(backend, 'raw_sentence_index', None), 'privacy_denied', ())
        fallback = date_recall.fallback_excerpt(
            debug.get('date_recall_pool', ()), date_interval, window, dates,
            debug['removed'], limit, privacy_denied=privacy_denied)
        if fallback:
            row, excerpt = fallback
            block = f"{row['date']} {excerpt}"
            while blocks and (len(blocks) >= config.top_k
                              or len('\n\n'.join(blocks + [block])) > limit
                              or (row['lane'] == 'assistant'
                                  and any(item['lane'] == 'assistant' for item in selected))):
                blocks.pop()
                selected.pop()
                final_rows.pop()
            debug['date_recall_floor'] = dict(
                id=row['id'], previous_gate=debug['removed'].pop(str(row['id'])))
            blocks.insert(0, block)
            final_rows.insert(0, row)
            selected.insert(0, dict(id=row['id'], message_ids=row['message_ids'],
                                 score=row['score'], lane=row['lane'],
                                 reason=['date_recall_floor'], date_excerpt=excerpt,
                                 summary_method=row.get('summary_method', 'P16')))
    debug.pop('date_recall_pool', None)
    if config.source_labels:
        for index, row in enumerate(final_rows):
            source = backend.engine.by[row['id']]
            day = row['date'][5:10]
            section = source.get('section_title') or (source.get('title') or '').removeprefix(row['date'] + ' 日印象 ') or '未命名'
            kind = f'日印象 {day} · {section}' if row['lane'] == 'diary' else f'聊天记忆 {day}'
            marked = f'[Assistant 记的 · {kind}] ' + blocks[index][len(row['date']) + 1:]
            proposed = blocks[:index] + [marked] + blocks[index + 1:]
            if len('\n\n'.join(proposed)) <= min(config.budget, P55_BUDGET):
                blocks[index] = marked
    if config.summary_budget_300:
        budget = min(config.budget, P55_BUDGET)
        base = '\n\n'.join(blocks)
        if len(base) > budget:
            raise ValueError('P55 cannot fit the selected base blocks without cutting them')
        p57 = None
        p57_reserve = 0
        raw_query = None
        audit = None
        if config.raw_sentence_lane:
            trigger = config.raw_sentence_trigger
            if trigger is not None and trigger.variant == 'A-turn-v3':
                raw_query, cues = recall_query_v3(current)
                status = 'no_hit' if raw_query else 'too_short' if cues else 'not_triggered'
                audit = debug['raw_sentence_audit'] = dict(triggered=bool(cues), cues=cues, status=status)
            else:
                raw_query = query if trigger is None else trigger.select_query(current, query)
        if config.raw_sentence_lane and config.raw_entity_trigger and entity_turn and entity_turn.primary:
            raw_query = raw_query or query
            if audit is not None:
                audit.update(triggered=True, status='no_hit')
        expanded_raw = (config.raw_top_k is not None or config.raw_min_rrf is not None
                        or config.raw_unit_index is not None or config.source_labels
                        or config.raw_privacy_ids is not None or config.raw_require_anchor)
        raw_candidates = []
        if raw_query is not None:
            started = time.perf_counter()
            p57_query = token_prefix(raw_query, backend.encoder.model.tokenizer, 510)
            if raw_query == query:
                vector = backend.encoder.encode([p57_query])[0] if blocked else backend.engine.qv[0]
            else:
                vector = backend.encoder.encode([p57_query])[0]
            if expanded_raw:
                audit = debug.setdefault('raw_sentence_audit', dict(triggered=True, cues=[], status='no_hit'))
                lane = config.raw_unit_index or backend.raw_sentence_index
                raw_candidates = list(lane.candidates(
                    p57_query, vector, now, window, limit=config.raw_top_k or 1,
                    threshold=0.10 if config.raw_min_rrf is None else config.raw_min_rrf,
                    labeled=config.source_labels, audit=audit,
                    privacy_ids=config.raw_privacy_ids,
                    anchor_turn=entity_turn if config.raw_require_anchor else None,
                    require_anchor=config.raw_require_anchor,
                    anchor_min_dot=config.raw_anchor_min_dot))
                if audit.get('privacy_discarded'):
                    audit['status'] = 'privacy_discard'
            elif audit is None:
                p57 = backend.raw_sentence_index.search(p57_query, vector, now, window)
            else:
                p57 = backend.raw_sentence_index.search(p57_query, vector, now, window, audit=audit)
            if p57 is not None:
                separator = 2 if blocks else 0
                if len(base) + separator + len(p57[0]) <= budget:
                    p57_reserve = separator + len(p57[0])
                else:
                    p57 = None
            if audit is not None and 'message_id' in audit:
                audit['status'] = 'selected' if p57 is not None else 'over_budget'
            timings['raw_sentence_lane'] = (time.perf_counter() - started) * 1000
        candidates = []
        for index, (row, item) in enumerate(zip(final_rows, selected)):
            if item['reason'][-1] != 'summary_only' or not runtime_sentence.allowed(
                    row, config.exclude_sensitive, include_diary=True):
                continue
            source = backend.engine.by[row['id']]
            if row.get('lane') == 'diary':
                choices = runtime_sentence.diary_choices(source)
                linked = lambda _: ()
            else:
                choices = runtime_sentence.chat_choices(
                    source.get('evidence_messages', source.get('messages', [])))
                linked = lambda message: neighbors(row['id'], message)
            for value, score, offset, literal, sentence, message in runtime_sentence.rank_choices(
                    current[:CURRENT_CHARS], choices, sentence_scores, config.threshold):
                if sentence not in base and runtime_sentence.confirmed_choice(
                        sentence, message, literal, linked):
                    candidates.append((value, score, -index, offset, sentence))

        by_block = [[] for _ in blocks]
        seen = set()
        additions = []
        for _, _, block_order, offset, sentence in sorted(candidates, reverse=True):
            index = -block_order
            if sentence in seen or len(by_block[index]) == P55_SENTENCES:
                continue
            seen.add(sentence)
            by_block[index].append((-offset, sentence))
            additions.append((index, len(sentence) + 1))
        total = len(base) + p57_reserve + sum(length for _, length in additions)
        for index, length in reversed(additions):
            if total <= budget:
                break
            by_block[index].pop()
            total -= length
        for index, choices in enumerate(by_block):
            if choices:
                sentences = [sentence for _, sentence in sorted(choices)]
                blocks[index] += '\n' + '\n'.join(sentences)
                selected[index]['summary_sentences'] = sentences
        if raw_candidates:
            delivered = debug['raw_delivered'] = []
            for candidate in raw_candidates:
                proposed = '\n\n'.join([*blocks, candidate['line']])
                if len(proposed) <= budget:
                    blocks.append(candidate['line'])
                    delivered.append(candidate)
            audit['status'] = 'selected' if delivered else 'over_budget'
        if config.raw_shadow_policy is not None:
            from ceyx.raw_shadow import evaluate

            shadow_query, cues = recall_query_v3(current)
            if entity_turn is not None and entity_turn.primary:
                shadow_query = shadow_query or query

            def shadow_vector():
                prefix = token_prefix(shadow_query, backend.encoder.model.tokenizer, 510)
                if shadow_query == query and not blocked:
                    return backend.engine.qv[0]
                return backend.encoder.encode([prefix])[0]

            shadow = evaluate(config.raw_shadow_policy, shadow_query, shadow_vector,
                              now, window, entity_turn, cues, budget, blocks)
            debug['raw_shadow'] = shadow
            if config.raw_shadow_deliver:
                lines = [unit['line'] for unit in shadow['units']]
                blocks.extend(lines)
                debug['raw_shadow_delivery'] = '\n\n'.join(lines)
                if lines:
                    p57 = None
        if p57 is not None:
            line, message_id = p57
            blocks.append(line)
            debug['raw_sentence_lane'] = dict(line=line, message_id=message_id)
    elif sentence_enabled and config.summary_sentence:
        # Allocate any remaining budget after all original blocks are admitted.
        for index, (row, item) in enumerate(zip(final_rows, selected)):
            if item['reason'][-1] != 'summary_only' or 'reviewed_summary' in item:
                continue  # Exact-quote blocks already carry the original text.
            if not runtime_sentence.allowed(row, config.exclude_sensitive, include_diary=True):
                continue
            if row.get('lane') == 'diary':
                sentence = runtime_sentence.extract_diary(
                    current[:CURRENT_CHARS], backend.engine.by[row['id']], sentence_scores, config.threshold)
            else:
                excerpt = extract_sentence(row['id'], row)
                sentence = excerpt[1] if excerpt is not None else None
            if sentence is None:
                continue
            addition = '\n' + sentence
            if len(addition) > SUMMARY_SENTENCE_CHARS or sentence in blocks[index]:
                continue
            updated = blocks.copy()
            updated[index] += addition
            assembled = '\n\n'.join(updated)
            if len(assembled) > config.budget or (
                    correction and correction.count_tokens(assembled) > correction.token_budget):
                continue
            blocks = updated
            item['summary_sentence'] = sentence
    if config.sameday_raw:

        started = time.perf_counter()
        cutoff = now.astimezone(timezone.utc)
        seen = set()
        remaining = budget - len('\n\n'.join(blocks))
        raw_additions = []
        ranked_days = {}
        for index, row in enumerate(final_rows):
            if row.get('lane') != 'diary' or row.get('intimacy_summary_only'):
                continue
            day = row['date']
            if day not in ranked_days:
                choices = backend.engine.sameday_choices(day, cutoff, window, backend.candidate)
                ranked_days[day] = runtime_sentence.rank_choices(
                    current[:CURRENT_CHARS], choices, sentence_scores, P56_THRESHOLD, limit=None)
            additions = []
            for value, score, _, literal, sentence, (ident, message) in ranked_days[day]:
                if (sentence in seen or any(sentence in block for block in blocks)
                        or not runtime_sentence.confirmed_choice(
                            sentence, message, literal, lambda part: neighbors(ident, part))):
                    continue
                clock = datetime.fromisoformat(message['timestamp']).astimezone(TIMEZONE).strftime('%H:%M')
                speaker = {'user': '用户', 'assistant': '助手'}[message['role']]
                line = f'原话 · {clock} · {speaker}：{sentence}'
                seen.add(sentence)
                additions.append((value, score, index, line))
                if len(additions) == P56_SENTENCES:
                    break
            raw_additions.extend(additions)
        discarded = set()
        total = sum(len(line) + 1 for _, _, _, line in raw_additions)
        for addition in sorted(raw_additions):
            if total <= remaining:
                break
            discarded.add(addition)
            total -= len(addition[-1]) + 1
        for addition in raw_additions:
            if addition not in discarded:
                _, _, index, line = addition
                selected[index].setdefault('sameday_raw', []).append(line)
                blocks[index] += '\n' + line
        timings['sameday_raw'] = (time.perf_counter() - started) * 1000
    timings.update(debug.get('stage_timings_ms', {}))
    timings['total'] = (time.perf_counter() - start) * 1000
    timings['other'] = max(0, timings['total'] - sum(timings.get(k, 0) for k in ('encoding', 'retrieval', 'subtraction', 'intimacy', 'rerank')))
    selected_ids = {i['id'] for i in selected}
    for row in head:
        if row['id'] not in selected_ids:
            debug['removed'].setdefault(str(row['id']), 'final_top_k')
    debug.setdefault('candidate_counts', {})['final'] = len(selected)
    if correction or 'date_recall_floor' in debug:
        debug['final'] = debug_rows(final_rows)
    else:
        debug['final'] = debug_rows([r for r in rows if r['id'] in selected_ids])
    for stage in ('retrieval', 'subtraction', 'intimacy', 'rerank', 'final'):
        for item in debug[stage]:
            item['removed_by'] = debug['removed'].get(str(item['id']))
    if entity_turn is not None:
        debug['entity_gate'] = entity_turn.audit(debug['removed'])
    if lifecycle is not None:
        lifecycle['selection_ms'] = (time.perf_counter() - selection_started) * 1000
    return Pack('\n\n'.join(blocks), selected, timings, debug=debug)


def policy_candidates(rows, exclude_sensitive=False, window=None):
    """Quota top5, optional exclusions, then top2: the annotation universe."""
    head, assistants = [], 0
    for row in rows:
        if row.get('lane') == 'assistant':
            if assistants:
                continue
            assistants += 1
        head.append(row)
        if len(head) == 5:
            break
    window = window or set()
    return [r for r in head
            if not ({str(i) for i in r.get('message_ids', [])} & window)
            and not (exclude_sensitive and (r.get('sensitive') or r.get('story')))][:2]


class SnapshotBackend:
    """Reuse frozen P21 reply600 corpus/vectors and unchanged P12/P15 retrieval."""
    def __init__(self, profile="fast", *, snapshot=None, models=None, wrap_engine=None, raw_sentence_directory=None):
        if profile not in ("fast", "legacy"):
            raise ValueError("rerank profile must be fast or legacy")
        self.profile = profile
        import os
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from pathlib import Path
        from ceyx.snapshot import CachedRetrieval, load_snapshot
        from ceyx.index import BGEEmbedder
        torch.set_num_threads(4)
        self.torch = torch
        if snapshot is None or models is None:
            raise ValueError("Provide a snapshot directory and a local models directory")
        snapshot, models = Path(snapshot), Path(models)
        self.engine, self.summaries, self.domains, self.quota_threshold = load_snapshot(snapshot)
        self.engine = (wrap_engine or CachedRetrieval)(self.engine)
        self.encoder = BGEEmbedder(models)
        if raw_sentence_directory is not None:
            from ceyx.raw_sentence_lane import RawSentenceLane

            self.raw_sentence_index = RawSentenceLane(Path(raw_sentence_directory),
                                                       Path(snapshot) / 'corpus.json')
        d = models / 'p15-bge-reranker-v2-m3'
        self.tokenizer = AutoTokenizer.from_pretrained(d, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(d, local_files_only=True).eval()
        if profile == 'fast':
            self.quantize_reranker()

    def quantize_reranker(self):
        torch = self.torch
        torch.backends.quantized.engine = 'x86'
        self.model = torch.ao.quantization.quantize_dynamic(
            self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

    def retrieve(self, query, now, candidates, window=None, dates=None, rerank_query=None, *,
                 date_query=None, date_intervals=None, sentence_limit=0, exclude_sensitive=True, rank_funnel=None, rerank_deadline=None, entity_turn=None,
                 intimacy_proactive_off=False, explicit_recall=False):
        e = self.engine
        query = token_prefix(query, self.encoder.model.tokenizer, 510)
        rerank_query = token_prefix(rerank_query if rerank_query is not None else query, self.tokenizer, 256)
        self.query_metrics = dict(retrieval_chars=len(query), rerank_chars=len(rerank_query),
            retrieval_tokens=len(self.encoder.model.tokenizer.encode(query, add_special_tokens=False)),
            rerank_tokens=len(self.tokenizer.encode(rerank_query, add_special_tokens=False)))
        t = time.perf_counter()
        e.qv = self.encoder.encode([query])
        e.qix = {('__inject__', 'original', False): 0}
        encoding = (time.perf_counter() - t) * 1000
        q = dict(id='__inject__', text=query, date=now.astimezone(TIMEZONE).date().isoformat(),
                 ts=now.isoformat(), split='live',
                 date_query=query if date_query is None else date_query)
        if explicit_recall:
            q['ignore_inferred_dates'] = True
        t = time.perf_counter()
        if sentence_limit:
            e.window = window or set()
        try:
            if date_intervals:
                q['date_interval'] = date_intervals[0]
            r = e.run(q, sources=('diary', 'user', 'assistant'), method='filter')
            if date_intervals and date_intervals[1] and not r['ranked']:
                q['date_interval'] = date_intervals[1]
                r = e.run(q, sources=('diary', 'user', 'assistant'), method='filter')
        finally:
            e.close()
        retrieval = (time.perf_counter() - t) * 1000
        # Subtract/filter the entire retrieved pool before the rerank budget.
        from collections import Counter
        rrf = Counter()
        for lists in r['lanes'].values():
            for lane in lists:
                for rank, ident in enumerate(lane, 1):
                    rrf[ident] += 1 / (10 + rank)
        pool = [self.candidate(i, rrf[i]) for i in r['ranked']]
        date_pool = pool if date_intervals else ()
        pool, self.last_debug = filter_pool(pool, window or set(), dates or [],
                                            sentence_limit=sentence_limit,
                                            exclude_sensitive=exclude_sensitive,
                                            reviewed_sentences=rank_funnel.reviewed_sentences if rank_funnel else frozenset(),
                                            entity_policy=entity_turn is not None,
                                            intimacy_proactive_off=intimacy_proactive_off,
                                            explicit_recall=explicit_recall)
        if date_intervals:
            eligible_ids = {row['id'] for row in pool}
            for row in date_pool:
                if row['id'] not in eligible_ids and runtime_sentence.pending(row):
                    self.last_debug['removed'].setdefault(str(row['id']), 'missing_summary')
            self.last_debug['date_recall_pool'] = date_pool
        if entity_turn is not None:
            pool = entity_turn.filter(pool, self.last_debug['removed'])
            if not pool:
                return [], dict(encoding=encoding, retrieval=retrieval, rerank=0.0)
        limit = 50 if self.profile == 'legacy' else min(candidates, 10)
        if rank_funnel is not None:
            limit = rank_funnel.rerank_limit
        ids = self.rerank_ids(pool, limit, sentence_limit)
        for candidate in pool:
            if candidate['id'] not in ids:
                self.last_debug['removed'][str(candidate['id'])] = 'rerank_budget'
        self.last_diagnostics = dict(
            retrieved={lane: dict(bm25=len(lists[0]), dense=len(lists[1]))
                       for lane, lists in r['lanes'].items()},
            before_assistant_gate=dict(Counter(e.by[i].get('lane', e.by[i]['source']) for i in ids)),
            assistant_threshold=self.quota_threshold)
        t = time.perf_counter()
        reviewed = {row['id']: row for row in pool if row.get('summary_method') == 'P50_reviewed'}
        scores = (self.rank_candidates(rerank_query, ids, reviewed) if rerank_deadline is None
                  else self.rank_before_deadline(rerank_query, ids, reviewed, rerank_deadline))
        if scores is None:
            self.last_debug['degraded'] = 'rerank_timeout'
            ranked = [row for row in pool if row['id'] in ids
                      and row['lane'] != 'assistant' and not row.get('access_denied')
                      and (row.get('intimacy_summary_only') or not runtime_sentence.pending(row))]
            self.last_debug['rerank'] = []
            self.last_debug['candidate_counts']['rerank'] = 0
            self.last_diagnostics['after_assistant_gate'] = dict(Counter(row['lane'] for row in ranked))
            return ranked, dict(encoding=encoding, retrieval=retrieval,
                                rerank=(time.perf_counter() - t) * 1000)
        rerank = (time.perf_counter() - t) * 1000
        if entity_turn is not None:
            entity_turn.scores.update((str(ident), float(score)) for ident, score in scores)
        admitted = {row['id']: row for row in pool}
        ranked = [dict(admitted[i], score=score) for i, score in scores]
        self.last_debug['candidate_counts']['rerank'] = len(ranked)
        self.last_debug['rerank'] = debug_rows(ranked)
        rows = []
        for row in ranked:
            if row['lane'] == 'assistant' and row['score'] < self.quota_threshold:
                self.last_debug['removed'][str(row['id'])] = 'assistant_threshold'
                continue
            rows.append(row)
        self.last_diagnostics['after_assistant_gate'] = dict(Counter(row['lane'] for row in rows))
        return rows, dict(encoding=encoding, retrieval=retrieval, rerank=rerank)

    def rerank_ids(self, pool, limit, sentence_limit):
        ids = []
        for row in pool:
            if sentence_limit and runtime_sentence.pending(row) and not row.get('intimacy_summary_only'):
                ids.append(row['id'])
            elif limit:
                ids.append(row['id'])
                limit -= 1
        return ids

    def rank_before_deadline(self, query, ids, reviewed, deadline):
        if not ids:
            return []
        if time.perf_counter() >= deadline:
            return None
        # HTTP inference is serialized. Never queue a second job behind a timed-out batch.
        pending = getattr(self, '_pending_rerank', None)
        if pending is not None and not pending.done():
            return None
        if pending is None:
            self._rerank_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='memlib-rerank')
        future = self._rerank_executor.submit(self.rank_candidates, query, ids, reviewed, deadline=deadline)
        self._pending_rerank = future
        done, _ = wait((future,), timeout=max(0, deadline - time.perf_counter()))
        if done:
            scores, finished_at = future.result()
            if finished_at < deadline:
                return scores
        return None

    def rank_candidates(self, query, ids, reviewed, *, deadline=None):
        from ceyx.snapshot import clip
        texts = [clip(query, reviewed[i]['quote'] if i in reviewed else self.engine.by[i]['text'],
                      200 if self.profile == 'fast' else 0) for i in ids]
        if deadline is None:
            scores = self.semantic_scores(query, texts)
            return sorted(zip(ids, scores), key=lambda pair: -pair[1])
        scores = self.semantic_scores(query, texts, deadline=deadline)
        ranked = sorted(zip(ids, scores), key=lambda pair: -pair[1]) if scores is not None else None
        return ranked, time.perf_counter()

    def semantic_scores(self, query, texts, *, deadline=None):
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 4):
                if deadline is not None and time.perf_counter() >= deadline:
                    return None
                pairs = [[query, text] for text in texts[start:start+4]]
                x = self.tokenizer(pairs, padding=True, truncation="only_second",
                                   max_length=512, return_tensors='pt')
                scores.extend(self.model(**x).logits.view(-1).float().tolist())
        return scores

    def candidate(self, ident, score):
        c = self.engine.by[ident]
        return dict(id=ident, score=score, date=c['date'],
                    summary=self.summaries.get(ident, {}).get('summary', ''),
                    quote=c['text'], lane=c.get('lane', c['source']),
                    message_ids=[m['message_id'] for m in c.get('messages', [])],
                    domain=self.domains.get(c.get('parent_id'), self.domains.get(ident)),
                    **({'access_denied': True} if c.get('access_denied') else {}),
                    intimacy=c.get('intimacy'), story=c.get('reality_mode') == 'story',
                    sensitive=c.get('intimacy') == 'intimate'
                    or self.domains.get(c.get('parent_id')) == 'intimacy'
                    or intimate_text(c['text']))


def main():
    import argparse
    import json
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('query')
    p.add_argument('--snapshot', required=True, help='Local snapshot directory')
    p.add_argument('--models', required=True, help='Local model directory')
    p.add_argument('--rerank-profile', choices=['fast', 'legacy'], default='fast')
    p.add_argument('--recency', action='store_true')
    p.add_argument('--now', default=datetime.now(TIMEZONE).isoformat())
    args = p.parse_args()
    backend = SnapshotBackend(args.rerank_profile, snapshot=args.snapshot, models=args.models)
    config = Config(backend=backend, rerank_profile=args.rerank_profile, recency=args.recency)
    print(json.dumps(asdict(inject(args.query, args.now, config=config)), ensure_ascii=False))

if __name__ == '__main__':
    main()
