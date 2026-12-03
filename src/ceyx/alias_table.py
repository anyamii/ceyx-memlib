"""Read the entity alias table again when its file changes."""
import json
import logging
from threading import Lock

from ceyx.entity_gate import EntityGate


def read_aliases(path):
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(rows, list):
        raise ValueError('alias table must be a list')
    for row in rows:
        if (not isinstance(row, dict)
                or not isinstance(row.get('canonical'), str)
                or not isinstance(row.get('confidence'), str)
                or not isinstance(row.get('surface'), list)
                or not all(isinstance(term, str) for term in row['surface'])):
            raise ValueError('invalid alias table entry')
    return rows


class ReloadingEntityGate(EntityGate):
    def __init__(self, corpus, summaries, path, max_df_ratio, score_floor):
        super().__init__(corpus, summaries, [], max_df_ratio, score_floor)
        self.alias_path = path
        self.alias_stamp = None
        self.alias_lock = Lock()
        self.reload_aliases(initial=True)

    def reload_aliases(self, *, initial=False):
        with self.alias_lock:
            try:
                stat = self.alias_path.stat()
            except FileNotFoundError:
                return
            except OSError:
                if initial:
                    raise
                logging.getLogger(__name__).exception('Cannot stat entity alias table')
                return
            stamp = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
            if stamp == self.alias_stamp:
                return
            try:
                rows = read_aliases(self.alias_path)
            except (OSError, ValueError):
                if initial:
                    raise
                logging.getLogger(__name__).exception('Cannot read entity alias table')
            else:
                # The ordinary gate builds the same name map without scanning the corpus.
                self.aliases = EntityGate((), {}, rows, self.max_df_ratio, self.score_floor).aliases
            self.alias_stamp = stamp

    def named_entities(self, text):
        self.reload_aliases()
        return super().named_entities(text)
