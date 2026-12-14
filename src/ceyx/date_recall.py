"""Date ranges and a bounded fallback for explicit date recall."""
from calendar import monthrange
from datetime import date, timedelta
import json
import re
from unicodedata import normalize

from .delivery_policy import delivery_policy
from .settings import load_settings

MONTHS = ('一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '十一', '十二')
DATE_FORM = re.compile(
    r'(?<![\d./])(?:(?P<year>20\d{2})[-./年]|(?<!-))(?P<month>\d{1,2})'
    r'(?P<sep>[-./月])(?P<day>\d{1,2})(?P<marker>[日号])?(?![\d./-])'
    r'|(?<![\d./月-])(?P<day_only>\d{1,2})号'
)
QUANTITY_UNIT = re.compile(
    r'\s*(?:公里|公尺|厘米|毫米|小时|千克|公斤|美元|个苹果|'
    r'[米元块倍分天周个度斤克秒岁次件](?![\u3400-\u9fff\U00020000-\U000323af])|'
    r'%|(?:kg|km|cm|mm|m|g|ms|s|min|h|hr|mb|gb|tb)\b)', re.IGNORECASE | re.ASCII,
)
MONTH_PART = re.compile(r'(?<!\d)(1[0-2]|0?[1-9]|十二|十一|[一二三四五六七八九十])月([上中下])旬')
WEEKDAY = '一二三四五六日'
TECHNICAL_PRODUCTS = frozenset("""
    python pytorch tensorflow node go rust java cuda sqlite postgres mysql redis docker linux
    kubernetes ios android macos windows ubuntu debian chrome firefox gpt gemini claude
    llama qwen deepseek codex react vue next django flask fastapi unity unreal blender photoshop
    node.js vue.js next.js postgresql http https tls ssl sql
""".split())
DOTTED_VERSION = re.compile(
    r'(?<![A-Za-z0-9_.])'
    r'(?:(?P<prefix>[A-Za-z][A-Za-z0-9_]*(?:[.-][A-Za-z][A-Za-z0-9_]*)*|版本|版号)'
    r'(?P<separator>[ \t]*(?:[.:-][ \t]*)?))?'
    r'(?P<number>\d+(?:\.\d+)+)(?!\d|\.\d|[月日号])'
)
DOTTED_CALENDAR_DATE = re.compile(r'20\d{2}\.\d{1,2}\.\d{1,2}')


def without_dotted_versions(text):
    def replace(match):
        prefix, separator, number = match.groups()
        # Calendar dates may follow a hyphenated prefix.
        if DOTTED_CALENDAR_DATE.fullmatch(number) and separator not in ('', '.'):
            return match[0]
        if prefix and separator in ('', '-', '.'):
            return ' '
        if prefix and (
            prefix.lower() in TECHNICAL_PRODUCTS
            or prefix in ('版本', '版号')
            or re.search(r'[0-9_]|[a-z][A-Z]|[A-Z]{2}[a-z]', prefix)
        ):
            return ' '
        if number.count('.') >= 2:
            return ' '
        return match[0]

    return DOTTED_VERSION.sub(replace, text)


def load_anchors(path):
    try:
        rows = json.loads(path.read_text())
        return {row['key']: date.fromisoformat(row['date']) for row in rows
                if row.get('source') and row.get('source_sha256')}
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return {}


def load_configured_anchors(directory):
    source_file = load_settings('date-anchors.json').get('source_file')
    return load_anchors(directory / source_file) if source_file else {}


def calendar_dates(text, today):
    """Yield valid explicit dates from normalized, version-filtered text."""
    for match in DATE_FORM.finditer(text):
        if (not match['year'] and match['sep'] in ('-', '.', '/') and not match['marker']
                and QUANTITY_UNIT.match(text, match.end())):
            continue
        month = int(match['month'] or today.month)
        day = int(match['day'] or match['day_only'])
        if match['day_only'] and day > today.day:
            previous = today.replace(day=1) - timedelta(days=1)
            month = previous.month
            years = (previous.year,)
        elif match['year']:
            years = (int(match['year']),)
        else:
            years = range(today.year, today.year - 9, -1)
        for year in years:
            try:
                value = date(year, month, day)
            except ValueError:
                continue
            if value <= today or match['year']:
                yield value
                break


def time_range(text, day):
    """Resolve calendar dates and bounded relative-date expressions."""
    text = without_dotted_versions(normalize('NFKC', text))
    now = date.fromisoformat(day)
    ranges = [(value, value) for value in calendar_dates(text, now)]
    for cue, delta in (('昨天', 1), ('昨晚', 1), ('前天', 2)):
        if cue in text:
            value = now - timedelta(days=delta)
            ranges.append((value, value))
    if '上周' in text:
        monday = now - timedelta(days=now.weekday())
        ranges.append((monday - timedelta(days=7), monday - timedelta(days=1)))
    if '国庆' in text:
        year = now.year - ((now.month, now.day) < (10, 1))
        ranges.append((date(year, 10, 1), date(year, 10, 7)))
    if '月初' in text:
        ranges.append((now.replace(day=1), now.replace(day=10)))
    if ranges:
        return min(a for a, b in ranges).isoformat(), max(b for a, b in ranges).isoformat(), 'anchored'
    return None, None, 'unresolved' if re.search('那天|上次', text) else 'absent'


def date_ranges(query, today, anchors=None):
    """Return the primary interval and the optional weaker interval."""
    text = without_dotted_versions(normalize('NFKC', query))
    if anchors:
        for key, cue in load_settings('date-anchors.json').get('cues', {}).items():
            start = anchors.get(key)
            if start and start <= today and re.search(cue, text):
                return (start, start), None
    if match := re.search(r'上周([一二三四五六日天])?', text):
        monday = today - timedelta(days=today.weekday() + 7)
        week = monday, monday + timedelta(days=6)
        if match[1]:
            day = monday + timedelta(days=WEEKDAY.index(match[1].replace('天', '日')))
            return (day, day), week
        return week, None
    if (value := next(calendar_dates(text, today), None)) is not None:
        return (value, value), None
    if match := MONTH_PART.search(text):
        month = int(match[1]) if match[1].isascii() else MONTHS.index(match[1]) + 1
        first = {'上': 1, '中': 11, '下': 21}[match[2]]
        year = today.year - ((month, first) > (today.month, today.day))
        last = min(first + 9, monthrange(year, month)[1]) if first < 21 else monthrange(year, month)[1]
        return (date(year, month, first), date(year, month, last)), None
    if '上个月' in text or '这个月' in text:
        end = today.replace(day=1) - timedelta(days=1) if '上个月' in text else today
        return (end.replace(day=1), end), None
    low, high, _ = time_range(text, today.isoformat())
    return (date.fromisoformat(low), date.fromisoformat(high)) if low else None, None


def fallback_excerpt(rows, interval, window, dates, removed, limit, *, privacy_denied=(), policy=None):
    policy = delivery_policy() if policy is None else policy
    low, high = (day.isoformat() for day in interval)
    for row in rows:
        day = row['date']
        if not low <= day <= high or removed.get(str(row['id'])) not in ('missing_summary', 'common_only'):
            continue
        message_ids = {str(ident) for ident in row.get('message_ids', ())}
        if (policy.blocks_date_fallback(row)
                or message_ids & window or not message_ids.isdisjoint(privacy_denied)
                or (row.get('lane') not in ('user', 'assistant', 'raw')
                    and dates and dates[0] <= day <= dates[-1])):
            continue
        quote, summary = row.get('quote') or '', row.get('summary') or ''
        if policy.blocks_date_text(quote, summary):
            continue
        available = min(120, limit - len(day) - 1)
        if available <= 0:
            return None
        excerpt = ' '.join((summary.strip() or quote).split())[:available].rstrip()
        if excerpt:
            return row, excerpt
    return None
