"""Build a P62 snapshot and optional evidence from synthetic JSONL scenes."""
from datetime import datetime
import json

from . import fake_models
from .evidence import revisions_agree, verifies_quote
from .index_cache import IndexScope
from .inject import P55_BUDGET
from .p62 import p62_config
from .raw_sentence_lane import RawSentenceLane
from .raw_sentence_render import role_display
from .retrieval_models import retrieval_models
from .snapshot import snapshot_data
from .first_layer import FirstLayerBackend


class SyntheticEvidenceResolver:
    def __init__(self, records):
        self.records = {row['id']: row for row in records}

    def quotes(self, source, query, now, previous):
        scene = self.records.get(source['section_id'])
        if (not scene or scene.get('visible', True) is not True
                or source.get('access_denied') or scene['day'] != source['date']
                or scene.get('revision', 1) != source.get('revision')):
            return []
        result = []
        for entry in scene.get('evidence', ()):
            if (entry.get('visible') is not True or entry.get('section_id') != source['section_id']
                    or entry.get('revision') is None or not revisions_agree(source, entry)):
                continue
            try:
                stamp = datetime.fromisoformat(entry['timestamp'])
            except (KeyError, TypeError, ValueError):
                continue
            quote = entry.get('quote')
            if (stamp.tzinfo is None or stamp >= now or not isinstance(quote, str)
                    or type(entry.get('start')) is not int or type(entry.get('end')) is not int
                    or not verifies_quote(entry.get('message', {}), entry, quote)
                    or not entry.get('message_id') or entry.get('role') not in ('user', 'assistant')):
                continue
            result.append(dict(message_id=entry['message_id'], section_id=source['section_id'],
                               date=stamp.astimezone(now.tzinfo).date().isoformat(),
                               rel_time='此前', speaker=role_display(entry['role'], 'candidate'),
                               text=quote[:80]))
        return result[:2]


def synthetic_config(path, *, include_diary_metadata=False):
    with path.open(encoding='utf-8') as stream:
        return synthetic_config_for_rows(
            [json.loads(line) for line in stream if line.strip()],
            include_diary_metadata=include_diary_metadata)


def synthetic_config_for_rows(scenes, *, include_diary_metadata=False):
    if any(not isinstance(scene.get('id'), str) or not scene['id'].strip() for scene in scenes):
        raise ValueError('Synthetic scene requires a nonempty ID')
    corpus = [
        dict(id=scene['id'], parent_id=scene['id'], section_id=scene['id'], source='diary',
             lane='diary', kind='scene', date=scene['day'], text=scene['body'],
             title=scene.get('title'), cues=scene.get('cues', ()),
             revision=scene.get('revision', 1), access_denied=scene.get('visible', True) is not True)
        for scene in scenes
    ]
    # Synthetic section rows carry the complete body supplied by the caller.
    for row, scene in zip(corpus, scenes):
        if scene.get('section_id'):
            row.update(section_id=scene['section_id'], parent_id=scene.get('parent_id', scene['id']),
                       diary_source='ceyx', section_number=scene.get('section_number', 1),
                       section_title=None, parent_title=scene.get('parent_title'),
                       section_complete=True, start=0, end=len(row['text']),
                       domain=scene.get('domain', 'general'))
    models = retrieval_models('fake')
    vectors = models.dense.encode([row['text'] for row in corpus])
    summaries = {row['id']: {'summary': (scene.get('summary') or '') if scene.get('section_id')
                                       else row['text'].strip()[:P55_BUDGET - len(row['date']) - 1]}
                 for row, scene in zip(corpus, scenes)}
    data = snapshot_data(corpus, vectors, summaries,
                         {scene['id']: scene.get('domain', 'general') for scene in scenes}, 0,
                         dimensions=fake_models.FakeDenseModel.dimensions)
    sentences = RawSentenceLane.from_snapshot(
        {'sentences': [], 'context': {}}, {'lengths': [], 'postings': {}}, vectors[:0])
    backend = FirstLayerBackend(None, 'A', data=data, models=models, cosine_floor=.30,
                                include_diary_metadata=include_diary_metadata,
                                sentence_index=sentences,
                                cache_scope=IndexScope('synthetic', None, 'synthetic'))
    backend.shadow_version = 'synthetic'
    backend.evidence_resolver = SyntheticEvidenceResolver(scenes)
    return p62_config(backend, threshold=.15)
