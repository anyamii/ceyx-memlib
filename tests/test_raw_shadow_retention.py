from datetime import datetime, timedelta
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

if find_spec("memlib") is not None:
    from memlib.raw_shadow import append, prune
else:
    from ceyx.raw_shadow import append, prune


class RawShadowRetentionTests(unittest.TestCase):
    def test_verbatim_block_and_retention(self):
        unit = dict(message_id='synthetic-1', text='合成原文', line='[synthetic] 合成原文')
        stamp = datetime.fromisoformat('2026-11-30T09:00:00+08:00')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shadow.jsonl'
            append('old', stamp - timedelta(days=31), 'synthetic', {'units': [unit]}, path=path)
            append('fresh', stamp, 'synthetic', {'units': [unit]}, path=path)
            prune(stamp, path=path)
            with path.open() as stream:
                row, = map(json.loads, stream)
            self.assertEqual(row['turn_id'], 'fresh')
            self.assertEqual(row['source'], 'raw')
            self.assertEqual(row['items'], [dict(id='synthetic-1', version='synthetic', text=unit['line'])])
            self.assertEqual(row['units'][0]['text'], unit['text'])
            self.assertEqual(row['block'], unit['line'])
            self.assertEqual(row['sha256'], hashlib.sha256(unit['line'].encode()).hexdigest())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
