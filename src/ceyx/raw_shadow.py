"""P131 policy and private JSONL sink for counterfactual raw recall."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import card_gate
from .settings import load_settings

_SETTINGS = load_settings("raw-shadow.json")
_DATA_DIR = os.environ.get("MEMLIB_RAW_SHADOW_DIR") or _SETTINGS.get("directory")
PRIVATE = (Path(_DATA_DIR).expanduser() if _DATA_DIR else
           Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "ceyx")
LOG = PRIVATE / _SETTINGS.get("log", "raw-shadow.jsonl")
SEED = PRIVATE / _SETTINGS.get("seed", "originals.json")
LEGACY = _SETTINGS.get("legacy", "history.jsonl")


def originals(path=SEED):
    return {str(row['id']): row for row in json.loads(path.read_text())} if path.exists() else {}


def source_messages(snapshot, private=PRIVATE):
    legacy = private / LEGACY
    with legacy.open(encoding='utf-8') as stream:
        history = {str(row['id']): row for row in map(json.loads, stream)}
    frozen = snapshot / SEED.name
    history.update(originals(frozen if frozen.exists() else private / SEED.name))
    return history


def load(backend, directory):
    from .privacy import raw_privacy_ids
    from .raw_units import build_units

    history = source_messages(directory.parent)
    rows = sorted(history.values(), key=lambda row: (datetime.fromisoformat(row['ts']), int(row['id'])))
    return build_units(backend.raw_sentence_index, rows), raw_privacy_ids(backend, rows)


def evaluate(policy, query, vector, now, window, entity_turn, cues, budget, blocks, *,
             threshold=.10, anchor_min_dot=.65, scan_limit=2):
    started = time.perf_counter()
    triggers = []
    if cues:
        triggers.append('explicit_recall_cue')
    if entity_turn is not None and entity_turn.primary:
        triggers.append('entity_gate')
    status = 'too_short' if cues else 'not_triggered'
    result = dict(triggers=triggers, status=status, units=[], privacy_discarded=0)
    if query is not None:
        lane, denied = policy
        audit = {}
        result['status'] = 'no_hit'
        for candidate in lane.candidates(query, vector(), now, window, limit=scan_limit, threshold=threshold,
                                         labeled=True, audit=audit, privacy_ids=denied,
                                         anchor_turn=entity_turn, require_anchor=True, anchor_min_dot=anchor_min_dot):
            if len('\n\n'.join([*blocks, candidate['line']])) > budget:
                if not result['units']:
                    result['status'] = 'over_budget'
                continue
            first = candidate['message_ids'][0]
            row = lane.rows[lane.by_message[first][0]]
            shared = (entity_turn.overlap(entity_turn.primary, card_gate.clean(row['anchor_text']))
                      if entity_turn is not None else ())
            result['units'].append(dict(message_id=first, message_ids=candidate['message_ids'],
                                        date=row['origin_jst'][:10], speaker=row['role'],
                                        text=row['text'], line=candidate['line'],
                                        reply_id=row['reply_id'], rrf=candidate['rrf'], dot=candidate['dot'],
                                        shared_entities=sorted(shared), privacy='passed'))
            blocks = [*blocks, candidate['line']]
            result['status'] = 'selected'
            if len(result['units']) == 2:
                break
        result['privacy_discarded'] = audit.get('privacy_discarded', 0)
        if result['status'] == 'no_hit' and result['privacy_discarded']:
            result['status'] = 'privacy_discard'
    result['elapsed_ms'] = (time.perf_counter() - started) * 1000
    return result


@contextmanager
def _log_lock(path):
    fd = os.open(path.with_suffix('.lock'), os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def prune(stamp, *, path=LOG):
    # Wait until the updated inject service has started using the shared lock.
    if not path.with_suffix('.lock').exists() or not path.exists():
        return
    cutoff = stamp - timedelta(days=30)
    with _log_lock(path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as source, tempfile.NamedTemporaryFile(
            dir=path.parent, prefix='.' + path.name + '.', delete=False
        ) as target:
            temp = Path(target.name)
            try:
                for line in source:
                    try:
                        expired = datetime.fromisoformat(json.loads(line)['ts']) < cutoff
                    except (ValueError, KeyError, TypeError):
                        expired = False
                    if not expired:
                        target.write(line)
                target.flush()
                os.fsync(target.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)


def append(turn_id, stamp, version, audit, *, path=LOG, include_text=True):
    units = [{key: value for key, value in row.items()
              if key != 'line' and (include_text or key != 'text')} for row in audit['units']]
    if not include_text:
        for unit, selected in zip(units, audit['units']):
            unit['text_sha256'] = hashlib.sha256(selected['text'].encode()).hexdigest()
    row = dict(audit, units=units, turn_id=turn_id, ts=stamp.isoformat(), snapshot=version, schema=1)
    lines = [unit.get('line', unit['text']) for unit in audit['units']]
    block = '\n\n'.join(lines)
    row.update(source='raw', sha256=hashlib.sha256(block.encode('utf-8')).hexdigest(),
               items=[dict(id=unit['message_id'], version=version,
                           **({'text': line} if include_text else {}))
                      for unit, line in zip(audit['units'], lines)])
    if include_text:
        row['block'] = block
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
    with _log_lock(path):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'a', encoding='utf-8') as stream:
            if os.fstat(stream.fileno()).st_mode & 0o077:
                raise PermissionError('P131 log must be private')
            stream.write(payload)


def log_turn(turn_id, stamp, version, audit):
    try:
        append(turn_id, stamp, version, audit,
               include_text=os.environ.get('MEMLIB_SHADOW_SLICE_TEXT', '1') != '0')
    except (OSError, ValueError):
        logging.error('P131 shadow log append failed')
