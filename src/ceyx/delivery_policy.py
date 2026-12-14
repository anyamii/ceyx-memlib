"""Delivery hooks. Without a configured policy, no source is eligible."""

from contextlib import contextmanager
from contextvars import ContextVar


class DeliveryDiagnostics:
    """The default sink exposes only stage names and elapsed times."""

    def rows(self, rows, removed=None):
        return []

    def pack(self, debug, timings):
        return {'stage_timings_ms': dict(timings)}

    def before_rerank(self, lanes, ids, corpus, threshold):
        return {}

    def after_rerank(self, diagnostics, rows):
        pass


class DeliveryPolicy:
    """Candidate, ranking and delivery hooks with a deny-by-default implementation."""

    diagnostics = DeliveryDiagnostics()
    allow_auxiliary_sources = False
    rules_sha256 = None

    def pool_options(self, config, query):
        return {}

    def filter_pool(self, rows, window, dates, *, diagnostics, **options):
        return [], dict(
            removed={str(row['id']): 'delivery_policy_unconfigured' for row in rows},
            candidate_counts={}, retrieval=[], subtraction=[], intimacy=[],
        )

    def policy_candidates(self, rows, exclude_sensitive=False, window=None):
        return []

    def candidate_sensitive(self, source, domain):
        return True

    def is_intimate(self, row):
        return True

    def blocks_candidate(self, row, exclude_sensitive, *, summary_exception=False):
        return True

    def blocks_excerpt(self, row, source):
        return True

    def blocks_date_fallback(self, row):
        return True

    def blocks_date_text(self, quote, summary):
        return True

    def blocks_rendered(self, row, text, options):
        return True

    def blocks_wire(self, source, selected, item, authorized):
        return True

    def section_gate(self, pack, backend, **context):
        return None

    def summary_only_text(self, row):
        return None

    def timeout_eligible(self, row):
        return False

    def reranked_eligible(self, row, threshold):
        return False

    def selection_head(self, rows, debug, config, sentence_enabled, expanded_selection, funnel):
        return [], set()

    def selection_eligible(self, row, **context):
        return False


_default_policy = DeliveryPolicy()
_registered_policy = _default_policy
_turn_policy = ContextVar("turn_delivery_policy", default=None)


def register_delivery_policy(policy):
    global _registered_policy
    _registered_policy = policy


def delivery_policy():
    return _turn_policy.get() or _registered_policy



@contextmanager
def use_delivery_policy(policy):
    token = _turn_policy.set(policy)
    try:
        yield
    finally:
        _turn_policy.reset(token)
