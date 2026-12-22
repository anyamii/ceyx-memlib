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

from .index import content_terms, term_overlap
from .delivery_policy import delivery_policy
from .settings import TIMEZONE, load_settings
from .explicit_recall import SCHEDULED, focused_query
from .recency import has_recency_intent, newest_within_topics
from .thread_correction import ThreadCorrection
from . import card_gate, date_recall, runtime_sentence
from .raw_sentence_trigger import RawSentenceTrigger, recall_query_v3
from .rank_funnel import RankFunnel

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
    diagnostic_sink: object = field(default=None, repr=False)

@dataclass
class Pack:
    text: str
    items: list
    timings_ms: dict
    policy_calibrated: bool = False
    debug: dict = field(default_factory=dict)


def is_intimate(row):
    return delivery_policy().is_intimate(row)


def filter_pool(rows, window, dates, **options):
    policy = delivery_policy()
    return policy.filter_pool(rows, window, dates, diagnostics=policy.diagnostics, clock=time.perf_counter, **options)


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
        lifecycle['inject_entered_at'] = datetime.now().astimezone().isoformat()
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
    policy = delivery_policy()
    diagnostics = config.diagnostic_sink if config.diagnostic_sink is not None else policy.diagnostics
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
        if (not isinstance(backend, SnapshotBackend) or not getattr(backend.engine, 'supports_offline_funnel', False)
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
            if policy.blocks_excerpt(row, source):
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
    pool_options = policy.pool_options(config, current)
    if blocked:
        rows, timings = [], {}
        _, debug = policy.filter_pool(rows, window, dates, diagnostics=diagnostics, clock=time.perf_counter)
    elif isinstance(backend, SnapshotBackend):
        options = dict(sentence_limit=runtime_sentence.MAX_CANDIDATES,
                       exclude_sensitive=config.exclude_sensitive) if sentence_enabled else {}
        options.update(pool_options, date_query=current)
        if config.diagnostic_sink is not None:
            options.update(diagnostics=diagnostics)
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
        rows, debug = policy.filter_pool(
            rows, window, dates, diagnostics=diagnostics, clock=time.perf_counter, entity_policy=entity_turn is not None, **pool_options)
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
    if config.intimacy_proactive_off:
        debug['intimate_memory_authorized'] = not pool_options.get('intimacy_proactive_off', False)
    debug['query_metrics'] = metrics
    debug.setdefault('rerank', diagnostics.rows(rows))
    if config.recency and not degraded:
        metrics['recency'] = has_recency_intent(current, previous_messages)
        if metrics['recency'] and isinstance(config.backend, SnapshotBackend):
            def eligible_for_recency(row):
                return (row['score'] >= config.threshold
                        and not policy.blocks_candidate(row, config.exclude_sensitive))

            rows = newest_within_topics(rows, config.backend.engine, eligible_for_recency)
    selected, blocks = [], []
    correction = config.thread_correction
    corrected = False
    final_rows = []
    proactive = entity_turn is not None and not entity_turn.explicit
    if proactive:
        rows = entity_turn.order(rows, degraded)
    head, third_only = policy.selection_head(
        rows, debug, config, sentence_enabled, expanded_selection, funnel)
    selection_budget = min(config.budget, P55_BUDGET) if config.summary_budget_300 else config.budget
    # RRF scores on the fallback path have no logit calibration.
    minimum = config.threshold if not degraded or config.threshold == math.inf else 0
    for row in head:
        if not policy.selection_eligible(
                row, proactive=proactive, entity_turn=entity_turn, degraded=degraded, debug=debug,
                window=window, minimum=minimum, config=config, sentence_enabled=sentence_enabled,
                selected=selected, expanded_selection=expanded_selection, third_only=third_only,
                funnel=funnel, backend=backend, final_rows=final_rows):
            continue
        sentence = None
        original_id = row['id']
        if correction and any(item['id'] == original_id for item in selected):
            continue
        state = correction.current_for(row, current, now) if correction else None
        restricted_summary = policy.summary_only_text(
            dict(row, summary='') if row.get('short_section_body') else row)
        if state is not None:
            debug['removed'][str(original_id)] = 'thread_superseded'
            if corrected or any(item['id'] == state.evidence_id for item in selected):
                continue
            replacement = correction.replacement(state, row, current)
            if replacement is None:
                continue
            row, block = replacement
            eligible, replacement_debug = policy.filter_pool(
                [row], window, dates, diagnostics=diagnostics, clock=time.perf_counter, **pool_options)
            if replacement_debug['removed'].get(str(row['id'])) == 'intimacy_proactive_off':
                debug['removed'][str(row['id'])] = 'intimacy_proactive_off'
            if (not eligible
                    or {str(i) for i in row.get('message_ids', [])} & window
                    or policy.blocks_candidate(row, config.exclude_sensitive)):
                continue
            restricted_summary = policy.summary_only_text(
                dict(row, summary='') if row.get('short_section_body') else row)
            if restricted_summary is not None:
                block = f"{row['date']} {restricted_summary}"
            elif row.get('intimacy_summary_only'):
                debug['removed'][str(original_id)] = 'missing_summary'
                continue
        elif row.get('intimacy_summary_only') and restricted_summary is None:
            debug['removed'][str(original_id)] = 'missing_summary'
            continue
        elif restricted_summary is not None:
            block = f"{row['date']} {restricted_summary}"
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
            if not config.summary_only and not row.get('short_section_body'):
                quote = row.get('quote', '')
                if not quote:
                    debug['removed'][str(original_id)] = 'missing_quote'
                    continue
                block += '\n' + quote
        if policy.blocks_rendered(row, block, pool_options):
            debug['removed'][str(original_id)] = 'intimacy_proactive_off'
            continue
        assembled = '\n\n'.join(blocks + [block])
        if len(assembled) > selection_budget or (
                correction and correction.count_tokens(assembled) > correction.token_budget):
            debug['removed'][str(original_id)] = 'budget'
            continue
        blocks.append(block)
        final_rows.append(row)
        corrected |= state is not None
        reason = ('intimacy_body_stripped' if restricted_summary is not None else
                  'thread_correction' if state is not None else
                  'runtime_sentence' if sentence is not None else
                  'summary_only' if config.summary_only else 'summary_and_exact_quote')
        selected.append(dict(id=row['id'], message_ids=row.get('message_ids', []),
                             score=row['score'], lane=row.get('lane'),
                             reason=['first_pass_top5' if degraded else 'reranked_top5',
                                     'assistant_quota_1', 'outside_window',
                                     'first_pass_score' if degraded else 'score_threshold', reason],
                             summary_method=row.get('summary_method', 'P16')))
        if (restricted_summary is None and state is None and sentence is None
                and row.get('short_section_body')):
            selected[-1].update(short_section_body=True, summary=row['summary'])
        if restricted_summary is not None:
            selected[-1]['summary'] = restricted_summary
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
        limit = selection_budget
        privacy_denied = getattr(getattr(backend, 'raw_sentence_index', None), 'privacy_denied', ())
        fallback = date_recall.fallback_excerpt(
            debug.get('date_recall_pool', ()), date_interval, window, dates,
            debug['removed'], limit, privacy_denied=privacy_denied, policy=policy)
        if fallback and not policy.blocks_rendered(*fallback, pool_options):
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
        attribution = load_settings("delivery-display.json").get("source_attribution", "assistant")
        for index, row in enumerate(final_rows):
            source = backend.engine.by[row['id']]
            day = row['date'][5:10]
            section = source.get('section_title') or (source.get('title') or '').removeprefix(row['date'] + ' 日印象 ') or '未命名'
            kind = f'日印象 {day} · {section}' if row['lane'] == 'diary' else f'聊天记忆 {day}'
            marked = f'[{attribution} · {kind}] ' + blocks[index][len(row['date']) + 1:]
            proposed = blocks[:index] + [marked] + blocks[index + 1:]
            if len('\n\n'.join(proposed)) <= min(config.budget, P55_BUDGET):
                blocks[index] = marked
    if config.summary_budget_300 and policy.allow_auxiliary_sources:
        budget = selection_budget
        base = '\n\n'.join(blocks)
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
            p57_query = token_prefix(raw_query, backend.encoder.tokenizer, 510)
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
            if (item.get('short_section_body') or item['reason'][-1] != 'summary_only'
                    or not runtime_sentence.allowed(row, config.exclude_sensitive, include_diary=True)):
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
            from .raw_shadow import evaluate

            shadow_query, cues = recall_query_v3(current)
            if entity_turn is not None and entity_turn.primary:
                shadow_query = shadow_query or query

            def shadow_vector():
                prefix = token_prefix(shadow_query, backend.encoder.tokenizer, 510)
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
    elif sentence_enabled and config.summary_sentence and policy.allow_auxiliary_sources:
        # Allocate any remaining budget after all original blocks are admitted.
        for index, (row, item) in enumerate(zip(final_rows, selected)):
            if (item.get('short_section_body') or item['reason'][-1] != 'summary_only'
                    or 'reviewed_summary' in item):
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
    if config.sameday_raw and policy.allow_auxiliary_sources:
        started = time.perf_counter()
        cutoff = now.astimezone(timezone.utc)
        seen = set()
        remaining = budget - len('\n\n'.join(blocks))
        raw_additions = []
        ranked_days = {}
        for index, row in enumerate(final_rows):
            restricted_summary = policy.summary_only_text(row)
            if (row.get('lane') != 'diary' or restricted_summary is not None
                    or row.get('intimacy_summary_only')):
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
                timestamp = datetime.fromisoformat(str(message['timestamp']).replace('Z', '+00:00'))
                if timestamp.tzinfo is None:
                    raise ValueError('explicit timezone required')
                clock = timestamp.astimezone(TIMEZONE).strftime('%H:%M')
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
    for row, item in zip(final_rows, selected):
        if 'cosine' in row:
            item['cosine'] = row['cosine']
    selected_ids = {i['id'] for i in selected}
    for row in head:
        if row['id'] not in selected_ids:
            debug['removed'].setdefault(str(row['id']), 'final_top_k')
    debug.setdefault('candidate_counts', {})['final'] = len(selected)
    if correction or 'date_recall_floor' in debug:
        debug['final'] = diagnostics.rows(final_rows)
    else:
        debug['final'] = diagnostics.rows([r for r in rows if r['id'] in selected_ids])
    for stage in ('retrieval', 'subtraction', 'intimacy', 'rerank', 'final'):
        for item in debug[stage]:
            item['removed_by'] = debug['removed'].get(str(item['id']))
    if entity_turn is not None:
        debug['entity_gate'] = entity_turn.audit(debug['removed'])
    if lifecycle is not None:
        lifecycle['selection_ms'] = (time.perf_counter() - selection_started) * 1000
    pack = Pack('\n\n'.join(blocks), selected, timings, debug=diagnostics.pack(debug, timings))
    if config.diagnostic_sink is not None and policy.allow_auxiliary_sources:
        # The private wire adapter still needs its authorization and delivery state.
        pack._delivery_context = {
            key: debug[key] for key in (
                'intimate_memory_authorized', 'sealed_candidates', 'raw_sentence_audit',
                'raw_shadow_delivery', 'card_gate', 'degraded',
            ) if key in debug
        }
    return pack


def policy_candidates(rows, exclude_sensitive=False, window=None):
    return delivery_policy().policy_candidates(rows, exclude_sensitive, window)


class SnapshotBackend:
    """Retrieve from a row-aligned snapshot using replaceable model backends."""

    def __init__(self, profile="fast", *, snapshot=None, wrap_engine=None,
                 raw_sentence_directory=None, data=None, models=None, sentence_index=None,
                 cache_scope=None):
        from .retrieval_models import retrieval_defaults

        if profile not in ("fast", "legacy"):
            raise ValueError("rerank profile must be fast or legacy")
        self.profile = profile
        if data is None:
            data = retrieval_defaults().snapshot(snapshot)
        self.engine, self.summaries, self.domains, self.quota_threshold = data
        self._section_ends = None
        if wrap_engine is not None:
            self.engine = wrap_engine(self.engine)
        if cache_scope is not None:
            self.engine.cache_scope = cache_scope
        if models is None:
            models = retrieval_defaults().models(profile)
        self.encoder = models.dense
        self.reranker = models.reranker
        self.tokenizer = self.reranker.tokenizer
        if raw_sentence_directory is not None:
            sentence_index = retrieval_defaults().sentences(raw_sentence_directory, snapshot)
        if sentence_index is not None:
            self.raw_sentence_index = sentence_index

    def retrieve(self, query, now, candidates, window=None, dates=None, rerank_query=None, *,
                 date_query=None, date_intervals=None, sentence_limit=0, exclude_sensitive=True, rank_funnel=None, rerank_deadline=None, entity_turn=None,
                 intimacy_proactive_off=False, explicit_recall=False, diagnostics=None):
        policy = delivery_policy()
        diagnostics = policy.diagnostics if diagnostics is None else diagnostics
        e = self.engine
        query = token_prefix(query, self.encoder.tokenizer, 510)
        rerank_query = token_prefix(rerank_query if rerank_query is not None else query, self.tokenizer, 256)
        self.query_metrics = dict(retrieval_chars=len(query), rerank_chars=len(rerank_query),
            retrieval_tokens=len(self.encoder.tokenizer.encode(query, add_special_tokens=False)),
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
        rrf = r.get('rrf')
        if rrf is None:
            rrf = Counter()
            for lists in r['lanes'].values():
                for lane in lists:
                    for rank, ident in enumerate(lane, 1):
                        rrf[ident] += 1 / (10 + rank)
        pool = [self.candidate(i, rrf[i]) for i in r['ranked']]
        if cosines := r.get('cosines'):
            for row in pool:
                if row['id'] in cosines:
                    row['cosine'] = cosines[row['id']]
        date_pool = pool if date_intervals else ()
        pool, self.last_debug = policy.filter_pool(pool, window or set(), dates or [],
                                            diagnostics=diagnostics, clock=time.perf_counter,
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
        limit = 50 if self.profile == 'legacy' else min(candidates, 10)
        if rank_funnel is not None:
            limit = rank_funnel.rerank_limit
        ids = self.rerank_ids(pool, limit, sentence_limit)
        for candidate in pool:
            if candidate['id'] not in ids:
                self.last_debug['removed'][str(candidate['id'])] = 'rerank_budget'
        self.last_diagnostics = diagnostics.before_rerank(r['lanes'], ids, e.by, self.quota_threshold)
        if not pool:
            return [], dict(encoding=encoding, retrieval=retrieval, rerank=0.0)
        t = time.perf_counter()
        reviewed = {row['id']: row for row in pool if row.get('summary_method') == 'P50_reviewed'}
        scores = (self.rank_candidates(rerank_query, ids, reviewed) if rerank_deadline is None
                  else self.rank_before_deadline(rerank_query, ids, reviewed, rerank_deadline))
        if scores is None:
            self.last_debug['degraded'] = 'rerank_timeout'
            terms = content_terms(query)
            lexical_ids = {ident for lexical, _ in r['lanes'].values() for ident in lexical}
            dense_ids = {ident for _, dense in r['lanes'].values() for ident in dense}
            ranked = []
            for row in pool:
                if row['id'] not in ids:
                    continue
                overlap = term_overlap(terms, content_terms(row['quote']))
                vector_only = row['id'] in dense_ids and row['id'] not in lexical_ids
                if policy.timeout_eligible(dict(row, timeout_overlap=overlap,
                                                timeout_vector_only=vector_only)):
                    ranked.append(row)
            self.last_debug['rerank'] = []
            self.last_debug['candidate_counts']['rerank'] = 0
            diagnostics.after_rerank(self.last_diagnostics, ranked)
            return ranked, dict(encoding=encoding, retrieval=retrieval,
                                rerank=(time.perf_counter() - t) * 1000)
        rerank = (time.perf_counter() - t) * 1000
        if entity_turn is not None:
            entity_turn.scores.update((str(ident), float(score)) for ident, score in scores)
        admitted = {row['id']: row for row in pool}
        ranked = [dict(admitted[i], score=score) for i, score in scores]
        self.last_debug['candidate_counts']['rerank'] = len(ranked)
        self.last_debug['rerank'] = diagnostics.rows(ranked)
        rows = []
        for row in ranked:
            if not policy.reranked_eligible(row, self.quota_threshold):
                self.last_debug['removed'][str(row['id'])] = 'assistant_threshold'
                continue
            rows.append(row)
        diagnostics.after_rerank(self.last_diagnostics, rows)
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
        texts = [self.reranker.prepare(
            query, reviewed[i]['quote'] if i in reviewed else self.engine.by[i]['text'],
            self.profile) for i in ids]
        if deadline is None:
            scores = self.semantic_scores(query, texts)
            return sorted(zip(ids, scores), key=lambda pair: -pair[1])
        scores = self.semantic_scores(query, texts, deadline=deadline)
        ranked = sorted(zip(ids, scores), key=lambda pair: -pair[1]) if scores is not None else None
        return ranked, time.perf_counter()

    def semantic_scores(self, query, texts, *, deadline=None):
        return self.reranker.score(query, texts, deadline=deadline)

    def candidate(self, ident, score):
        c = self.engine.by[ident]
        parent = c.get('parent_id')
        domain = (c.get('domain') if c.get('section_number')
                  else self.domains.get(parent, self.domains.get(ident)))
        summary = self.summaries.get(ident, {}).get('summary', '')
        ceyx_section = bool(c.get('section_id') and c.get('diary_source') == 'ceyx')
        short_section_body = False
        if ceyx_section and not (summary or '').strip():
            if getattr(self, '_section_ends', None) is None:
                section_ends = {}
                for source in self.engine.by.values():
                    if source.get('section_id') and source.get('diary_source') == 'ceyx':
                        key = (source.get('parent_id'), source['section_id'])
                        section_ends[key] = max(section_ends.get(key, 0), source.get('end') or 0)
                self._section_ends = section_ends
            text = c['text']
            heading = f"## {c['section_title']}\n" if c.get('section_title') is not None else ''
            body = text.removeprefix(heading) if heading else text
            # Observed fragment offsets alone do not establish section completeness.
            if (c.get('section_complete') is True and c.get('start') == 0 and c.get('end') == len(text)
                    and c['end'] == self._section_ends[(parent, c['section_id'])]
                    and 0 < len(body) < 200 and body.strip()):
                summary = body
                short_section_body = True
        return dict(id=ident, score=score, date=c['date'],
                    summary=summary, ceyx_section=ceyx_section, short_section_body=short_section_body,
                    title=c.get('title'), section_title=c.get('section_title'),
                    quote=c['text'], lane=c.get('lane', c['source']),
                    message_ids=[m['message_id'] for m in c.get('messages', [])],
                    domain=domain, section_number=c.get('section_number'),
                    **({'access_denied': True} if c.get('access_denied') else {}),
                    intimacy=c.get('intimacy'), story=c.get('reality_mode') == 'story',
                    sensitive=delivery_policy().candidate_sensitive(c, domain))


def main():
    import argparse
    import json
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('query')
    p.add_argument('--rerank-profile', choices=['fast', 'legacy'], default='fast')
    p.add_argument('--recency', action='store_true')
    p.add_argument('--now', default=datetime.now().astimezone().isoformat())
    args = p.parse_args()
    config = Config(rerank_profile=args.rerank_profile, recency=args.recency)
    print(json.dumps(asdict(inject(args.query, args.now, config=config)), ensure_ascii=False))

if __name__ == '__main__':
    main()
