from datetime import date, datetime

import pytest

from importlib.util import find_spec

if find_spec("memlib") is not None:
    from memlib.date_recall import date_ranges, fallback_excerpt
    from memlib.scene_delivery import SceneDeliveryPolicy
else:
    from ceyx.date_recall import date_ranges, fallback_excerpt
    from ceyx.scene_delivery import SceneDeliveryPolicy


@pytest.mark.parametrize(('query', 'low', 'high'), [
    ('11-05', '2026-11-05', '2026-11-05'),
    ('11/5', '2026-11-05', '2026-11-05'),
    ('11.5', '2026-11-05', '2026-11-05'),
    ('11月5号', '2026-11-05', '2026-11-05'),
    ('12月5号', '2025-12-05', '2025-12-05'),
    ('2024年11月5号', '2024-11-05', '2024-11-05'),
    ('上个月', '2026-10-01', '2026-10-31'),
    ('这个月', '2026-11-01', '2026-11-27'),
    ('十月中旬', '2026-10-11', '2026-10-20'),
    ('十月上旬', '2026-10-01', '2026-10-10'),
    ('10月下旬', '2026-10-21', '2026-10-31'),
])
def test_date_forms(query, low, high):
    primary, secondary = date_ranges(query, date(2026, 11, 27))
    assert tuple(map(str, primary)) == (low, high)
    assert secondary is None


DOTTED_DATE_CASES = [
    ('What happened on 9.2?', '2026-09-02'),
    ('remember 5.3', '2026-05-03'),
    ('date: 9.2', '2026-09-02'),
    ('date:9.2', '2026-09-02'),
    ('meeting 5.3', '2026-05-03'),
    ('at 12.13', '2026-12-13'),
    ('since 4.16', '2026-04-16'),
    ('上次 meeting 9.2 聊了什么', '2026-09-02'),
    ('Python 3.12.5', None),
    ('v3.12', None),
    ('customTool 3.12', None),
    ('tool2 3.12', None),
    ('custom_tool 3.12', None),
    ('版号 3.12', None),
    ('Python 3.12', None),
    ('Python - 3.12', None),
    ('gpt-6.2', None),
    ('PyTorch 2.5', None),
    ('Go 1.22', None),
    ('CUDA 12.4', None),
    ('SQLite 3.12', None),
    ('iOS 11.2', None),
    ('3.12.5', None),
    ('3.12.5号', None),
    ('Gemini 2.5, Claude 3.5, v1.2.3, 版本 9.2, P263.4', None),
    ('Python 3.12，9.2 那天', '2026-09-02'),
    ('gpt-6.2，8.3 那天', '2026-08-03'),
    ('9.2', '2026-09-02'),
    ('8.3', '2026-08-03'),
    ('12.13', '2026-12-13'),
    ('4/16', '2026-04-16'),
    ('Go 4/16', '2026-04-16'),
    ('Go 12月13号', '2026-12-13'),
    ('Go 12.13日', '2026-12-13'),
    ('Go 12.13号', '2026-12-13'),
    ('Go 9.2号', '2026-09-02'),
]


@pytest.mark.parametrize(('query', 'expected'), DOTTED_DATE_CASES)
def test_dotted_dates_and_version_prefixes(query, expected):
    today = date(2026, 12, 13)
    target = date.fromisoformat(expected) if expected else None
    assert date_ranges(query, today) == ((target, target) if target else None, None)


def test_weekday_precedes_week():
    primary, secondary = date_ranges('上周三干嘛了', date(2026, 11, 27))
    assert primary == (date(2026, 11, 18),) * 2
    assert secondary == (date(2026, 11, 16), date(2026, 11, 22))
    assert date_ranges('普通问题', date(2026, 11, 27)) == (None, None)


@pytest.mark.parametrize('reason', ['missing_summary', 'common_only'])
def test_fallback_skips_window_intimacy_and_denied_rows(reason):
    day = date(2026, 11, 5)
    source = dict(id='ordinary', lane='diary', date=str(day), message_ids=['12'],
                  quote='早餐\n烤了吐司', summary='')
    rows = [
        dict(source, id='window', message_ids=['11']),
        dict(source, id='private', intimacy='intimate'),
        dict(source, id='denied', access_denied=True),
        dict(source, id='story', story=True),
        source,
    ]
    policy = SceneDeliveryPolicy()
    removed = {row['id']: reason for row in rows}
    assert fallback_excerpt(rows, (day, day), {'11'}, [], removed, 300, policy=policy) == (
        source, '早餐 烤了吐司')
    assert fallback_excerpt(rows, (day, day), {'11'}, [str(day)], removed, 300, policy=policy) is None
    assert fallback_excerpt(rows, (day, day), {'11'}, [], removed, 8, policy=policy) is None


@pytest.mark.parametrize(('query', 'today', 'low', 'high'), [
    ('2025年5月1日', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('2025/5/1', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('2025.5.1', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('12.25', '2026-05-05', '2025-12-25', '2025-12-25'),
    ('国庆去哪玩了', '2026-05-05', '2025-10-01', '2025-10-07'),
    ('跑了 3.5 公里', '2026-12-13', None, None),
    ('大概 3-5 天', '2026-12-13', None, None),
    ('吃掉 1/2 个苹果', '2026-12-13', None, None),
    ('Linux 6.12 发布了', '2026-12-13', None, None),
    ('考了 15/20 分，昨天发生了什么', '2026-05-05', '2026-05-04', '2026-05-04'),
    ('on-2026.5.1', '2026-12-13', '2026-05-01', '2026-05-01'),
    ('2/30，后来 3/1', '2026-05-05', '2026-03-01', '2026-03-01'),
    ('2/29', '2026-05-05', '2024-02-29', '2024-02-29'),
    ('3.5km', '2026-12-13', None, None),
    ('3-5%', '2026-12-13', None, None),
])
def test_shared_date_regressions(query, today, low, high):
    expected = tuple(map(date.fromisoformat, (low, high))) if low else None
    assert date_ranges(query, date.fromisoformat(today)) == (expected, None)


@pytest.mark.parametrize("query, expected", [
    ("5.1 天气怎么样", "2026-05-01"),
    ("5.1 个人总结", "2026-05-01"),
    ("5.1 分享给你的歌", "2026-05-01"),
    ("5.1 周末去哪玩了", "2026-05-01"),
    ("5.1 米兰游记", "2026-05-01"),
    ("5.1 次日出发", "2026-05-01"),
    ("3.5 公里", None),
    ("3-5 天", None),
    ("1/2 个苹果", None),
    ("3.5 美元", None),
    ("延迟 1.27 s", None),
    ("HTTP 1.1 协议", None),
])
def test_quantity_units_and_calendar_dates(query, expected):
    today = datetime.fromisoformat("2026-05-05").date()
    target = datetime.fromisoformat(expected).date() if expected else None
    assert date_ranges(query, today) == ((target, target) if target else None, None)
