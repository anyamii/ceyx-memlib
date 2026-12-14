"""Settings shared by recall, indexing and delivery."""

import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def load_settings(filename, *, path=None):
    """Read a JSON settings object from an explicit file or configured directory."""
    explicit = path is not None
    if not explicit:
        directory = os.environ.get('MEMLIB_CONFIG_DIR') or os.environ.get('MEMLIB_PRIVATE_CONFIG_DIR')
        if not directory:
            return {}
        path = Path(directory) / filename
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        if explicit:
            raise
        return {}
    if not isinstance(data, dict):
        raise ValueError('settings must be a JSON object')
    return data


TIMEZONE = ZoneInfo(load_settings('calendar.json').get('timezone', 'UTC'))
