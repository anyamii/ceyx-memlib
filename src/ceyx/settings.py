"""Shared runtime settings for calendar operations."""
import os
from zoneinfo import ZoneInfo


TIMEZONE = ZoneInfo(os.getenv("CEYX_TIMEZONE", "UTC"))
