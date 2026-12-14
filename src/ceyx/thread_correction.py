"""Offline P43 correction over an explicitly supplied synthetic diary snapshot."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
import re

from .settings import TIMEZONE, load_settings

HISTORY = re.compile(
    r"当时|那天|上次|曾经|最初|此前|之前|昨天|昨晚|前天|上周|国庆|月初"
    r"|(?:20\d{2}[-年])?\d{1,2}[-./月]\d{1,2}(?:日|号)?|\d{1,2}号"
)
STORY = re.compile(load_settings('delivery-privacy.json').get('story_request', r'(?!)'))


@dataclass(frozen=True)
class State:
    thread_id: str
    key: str
    value: str
    evidence_id: str
    revision: str
    effective_at: datetime
    visible_at: datetime


@dataclass(frozen=True)
class ThreadCorrection:
    states: tuple[State, ...]
    evidence: Mapping[str, dict]
    count_tokens: Callable[[str], int]
    token_budget: int

    def current_for(self, row, query, now):
        """Return the newer state, or the old state itself for an ambiguous update."""
        if HISTORY.search(query):
            return None
        old = next((state for state in self.states if state.evidence_id == row['id']
                    and state.revision == row.get('revision')), None)
        if old is None:
            return None
        cutoff_day = now.astimezone(TIMEZONE).date().isoformat()
        visible = [state for state in self.states
                   if (state.thread_id, state.key) == (old.thread_id, old.key)
                   and state.effective_at <= now and state.visible_at < now
                   and (self.evidence.get(state.evidence_id, {}).get('date') or '') < cutoff_day]
        if not visible:
            return None
        latest = max(state.effective_at for state in visible)
        if latest < old.effective_at:
            return None
        current = [state for state in visible if state.effective_at == latest]
        if len({state.value for state in current}) != 1:
            return old
        return current[0] if current[0].value != old.value else None

    def replacement(self, state, row, query):
        evidence = self.evidence.get(state.evidence_id)
        if (state.evidence_id == row['id'] or not evidence
                or evidence.get('id') != state.evidence_id
                or evidence.get('revision') != state.revision
                or evidence.get('accessible') is not True
                or evidence.get('lane') != 'diary'
                or not evidence.get('date')
                or (evidence.get('story') and not STORY.search(query))):
            return None
        summary = evidence.get('summary') or ''
        if (not state.value or len(state.value.splitlines()) != 1
                or state.value not in summary or state.value not in (evidence.get('quote') or '')):
            return None
        block = f"后来（{evidence['date']}，日印象 {state.evidence_id}）：〔{state.value}〕"
        if len(block) > 80:
            return None
        return dict(evidence, score=row['score']), block
