"""Render original-message prefixes from role IDs."""

from .settings import load_settings


ROLE_DISPLAY = load_settings('role-display.json')


def role_display(role, context):
    return ROLE_DISPLAY.get(context, {}).get(role, role)


def candidate_prefix(role, stamp, *, labeled):
    names = ROLE_DISPLAY.get('candidate', {})
    speaker = names.get(role, names.get('assistant', role))
    if labeled:
        return f"[原话 · {speaker} · {stamp:%m-%d}]"
    return f"原话 · {stamp:%m-%d %H:%M} · {speaker}："


def search_prefix(role, clock):
    speaker = role_display(role, 'search')
    return f"原话 · {clock} · {speaker}："
