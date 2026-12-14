"""Synthetic, single-tenant memory retrieval prototype."""
from importlib import import_module

from .store import Store
from .recall import Recall, Options
from .keyterm import KeytermGate
from .gate import Gate
from .settings import load_settings

__all__ = ["Store", "Recall", "Options", "Gate", "KeytermGate"]

for plugin in load_settings("plugins.json").get("modules", ()):
    try:
        import_module(plugin)
    except ModuleNotFoundError as error:
        if error.name != plugin and not plugin.startswith(f'{error.name}.'):
            raise
