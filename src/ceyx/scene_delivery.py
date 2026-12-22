"""Delivery policy for owner-scoped scenes in the offline CLI."""
from .delivery_policy import DeliveryDiagnostics, DeliveryPolicy
from .delivery_privacy import RULES_SHA256, delivery_intimacy


class SceneDiagnostics(DeliveryDiagnostics):
    def pack(self, debug, timings):
        return {key: debug[key] for key in ('raw_sentence_audit', 'degraded') if key in debug}


class SceneGate:
    explicit = False
    candidate = None

    @staticmethod
    def blocks(source):
        return (source.get('access_denied') or source.get('domain', 'general') != 'general'
                or delivery_intimacy(dict(source, quote=source['text'])))

    @staticmethod
    def reviewed_normal(source):
        return False

    @staticmethod
    def apply(items, cards):
        return items, cards, None


class SceneDeliveryPolicy(DeliveryPolicy):
    diagnostics = SceneDiagnostics()
    rules_sha256 = RULES_SHA256

    def pool_options(self, config, query):
        return {'intimacy_proactive_off': True}

    def filter_pool(self, rows, window, dates, *, diagnostics, **options):
        allowed = [row for row in rows if not self.blocks_candidate(row, True)
                   and not (dates and dates[0] <= row['date'] <= dates[-1])]
        removed = {str(row['id']): 'scene_ineligible' for row in rows if row not in allowed}
        pending = [row for row in allowed if row.get('ceyx_section')
                   and not (row.get('summary') or '').strip()]
        for row in pending:
            removed[str(row['id'])] = 'missing_summary'
        allowed = [row for row in allowed if row not in pending]
        return allowed, dict(removed=removed, candidate_counts={}, retrieval=[], subtraction=[], intimacy=[])

    def candidate_sensitive(self, source, domain):
        return SceneGate.blocks(dict(source, domain=domain))

    def blocks_candidate(self, row, exclude_sensitive, *, summary_exception=False):
        return bool(row.get('access_denied') or row.get('story') or row.get('sensitive')
                    or delivery_intimacy(row))

    def blocks_date_fallback(self, row):
        return (self.blocks_candidate(row, True)
                or (row.get('ceyx_section') and not (row.get('summary') or '').strip()))

    def blocks_excerpt(self, row, source):
        return self.blocks_candidate(row, True) or SceneGate.blocks(source)

    def blocks_date_text(self, quote, summary):
        return delivery_intimacy(dict(quote=quote, summary=summary))

    def blocks_rendered(self, row, text, options):
        return delivery_intimacy(dict(row, summary=text))

    def blocks_wire(self, source, selected, item, authorized):
        return SceneGate.blocks(source) or self.blocks_date_text(item['text'], item['summary'])

    def section_gate(self, pack, backend, **context):
        return SceneGate()

    def timeout_eligible(self, row):
        return (row['score'] >= .03 and row['timeout_overlap'] >= .15
                and not self.blocks_candidate(row, True))

    def reranked_eligible(self, row, threshold):
        return not self.blocks_candidate(row, True)

    def selection_head(self, rows, debug, config, sentence_enabled, expanded_selection, funnel):
        return rows[:2], set()

    def selection_eligible(self, row, *, minimum, **options):
        return row['score'] >= minimum and not self.blocks_candidate(row, True)
