"""Shared synthetic CLI checks for the private source and the installed wheel."""
from importlib import import_module
from importlib.util import find_spec
import json

PACKAGE = 'ceyx' if find_spec('ceyx') is not None else 'memlib'
offline = import_module(f'{PACKAGE}.synthetic_cli')


def test_exam_uses_p62_to_deliver_answers_and_abstain(monkeypatch, capsys):
    for argv in (['ceyx-exam'], ['ceyx-exam', '--embedder', 'fake']):
        monkeypatch.setattr('sys.argv', argv)
        assert offline.exam_main() == 0
        grades = json.loads(capsys.readouterr().out)
        assert len(grades) == 13
        assert all(row['passed'] and not row['delivered_without_answer'] for row in grades)
        assert [row['first'] for row in grades] == [True, True] + [False] * 11
        assert [row['final'] for row in grades] == [True, True] + [False] * 11


def test_demo_writes_actual_delivery_sidecar(monkeypatch, tmp_path, capsys):
    sidecar = tmp_path / 'sidecar.jsonl'
    monkeypatch.setattr('sys.argv', ['ceyx-demo', '--sidecar', str(sidecar), '--require-vector'])
    offline.demo_main()
    assert capsys.readouterr().out.splitlines() == [
        '[Ceyx Recall]',
        '- 2030-05-01 · The observatory telescope was calibrated in the west dome.',
        '[/Ceyx Recall]',
    ]
    assert json.loads(sidecar.read_text())['delivered_ids'] == ['example-telescope']


def test_custom_corpus_requires_the_actual_answer(tmp_path, monkeypatch, capsys):
    scenes = tmp_path / 'scenes.jsonl'
    scenes.write_text(json.dumps(dict(id='target', day='2030-05-01', title='Observatory telescope',
                                      body='The observatory telescope was calibrated in the west dome.',
                                      cues=['telescope', 'observatory'])))
    exam = tmp_path / 'exam.jsonl'
    exam.write_text(json.dumps(dict(id='wrong-answer', query='Where was the observatory telescope calibrated?',
                                    expected='target', answer='south dome')))
    monkeypatch.setattr('sys.argv', ['ceyx-exam', str(exam), '--scenes', str(scenes)])
    assert offline.exam_main() == 1
    row, = json.loads(capsys.readouterr().out)
    assert row == dict(id='wrong-answer', first=True, final=True,
                       delivered_without_answer=True, passed=False)


def test_exam_accepts_custom_scene_labels():
    scene = dict(id="pump", day="2030-05-01", title="Pump inspection",
                 body="The pump is beneath the atrium.", cues=["pump", "atrium"])
    exam = [dict(id="correct", query="Where is the pump?", expected="custom-label",
                 answer="ATRIUM")]
    correct, = offline.grade(exam, [scene], {"custom-label": "pump"})
    assert correct == dict(id="correct", first=True, final=True,
                           delivered_without_answer=False, passed=True)


def test_grade_rejects_answer_text_delivered_for_the_wrong_id(monkeypatch):
    class FakeRecall:
        first = ["target"]

        def __init__(self, scenes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            pass

        def recall(self, query, now):
            return "West dome", [dict(id="other")]

    monkeypatch.setattr(offline, "OfflineRecall", FakeRecall)
    row, = offline.grade([dict(id="wrong-id", query="Where?", expected="target",
                               answer="west dome")], [dict(id="target"), dict(id="other")], {})
    assert row == dict(id="wrong-id", first=True, final=False,
                       delivered_without_answer=False, passed=False)


def test_cli_ingest_and_recall(tmp_path, monkeypatch, capsys):
    if find_spec(f"{PACKAGE}.write") is None:
        import pytest
        pytest.skip("write package comes from the VPS export source")
    cli = import_module(f'{PACKAGE}.cli')
    args = ['ceyx', '--database', str(tmp_path / 'scenes.db'), '--owner', 'fixture']
    monkeypatch.setattr('sys.argv', args + ['ingest', str(offline.fixture('examples/scenes.jsonl'))])
    cli.main()
    assert len(capsys.readouterr().out.splitlines()) == 3
    monkeypatch.setattr('sys.argv', args + ['recall', 'Where was the observatory telescope calibrated?',
                                           '--at', offline.EXAMPLE_TIME.isoformat()])
    cli.main()
    assert 'west dome' in capsys.readouterr().out


def test_timeout_rejects_exam_negatives(monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv('CEYX_EMBEDDER', 'fake')
    scenes = offline.jsonl(offline.fixture('examples/scenes.jsonl'))
    questions = offline.jsonl(offline.fixture('eval/synthetic.jsonl'))
    with offline.OfflineRecall(scenes) as runner:
        runner.config = replace(runner.config, rerank_budget_seconds=1)
        monkeypatch.setattr(runner.backend, 'rank_before_deadline', lambda *args: None)
        for question in questions:
            block, items = runner.recall(question['query'], offline.EXAMPLE_TIME)
            if question['expected']:
                assert runner.backend.last_debug['degraded'] == 'rerank_timeout'
                assert question['answer'] in block
            else:
                assert (block, items) == ('', []), question['id']


def test_long_scene_survives_summary_budget():
    body = 'Pump beneath the atrium. ' * 30
    scene = dict(id='sample', day='2030-05-01', body=body)
    with offline.OfflineRecall([scene]) as runner:
        block, items = runner.recall('Pump beneath the atrium', offline.EXAMPLE_TIME)
    assert 'Pump beneath the atrium.' in block
    assert [item['id'] for item in items] == ['sample']


def test_cli_recall_explains_uninitialized_database(tmp_path, monkeypatch, capsys):
    import pytest

    if find_spec(f'{PACKAGE}.write') is None:
        pytest.skip('write package comes from the VPS export source')
    cli = import_module(f'{PACKAGE}.cli')
    database = tmp_path / 'empty.db'
    database.touch()
    monkeypatch.setattr('sys.argv', ['ceyx', '--database', str(database), '--owner', 'fixture', 'recall', 'Pump'])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert 'initialize the database with ingest or ceyx-mcp first' in capsys.readouterr().err


def test_offline_recall_ignores_chinese_function_words():
    scenes = [
        dict(id='desk', day='2030-05-01', body='这个是我的书桌。'),
        dict(id='door', day='2030-05-01', body='是谁把门打开的？'),
    ]
    with offline.OfflineRecall(scenes) as runner:
        for query in ('这是什么', '这个是什么', '那个是什么', '是谁'):
            assert runner.recall(query, offline.EXAMPLE_TIME) == ('', [])


def test_demo_supports_chinese_query(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['ceyx-demo', '--query', '天文台望远镜在哪里校准的？'])
    offline.demo_main()
    assert '西穹顶' in capsys.readouterr().out


def test_diary_fts_metadata_is_opt_in():
    from datetime import datetime, timezone

    synthetic = import_module(f'{PACKAGE}.synthetic_backend')
    scenes = [
        dict(id='metadata', day='2030-05-01', body='A garden was watered.',
             title='telescope 2030-05-01 今天', cues=['calibration']),
        dict(id='body', day='2030-05-01', body='The telescope calibration was completed.'),
    ]
    default = synthetic.synthetic_config_for_rows(scenes).backend.engine
    legacy = synthetic.synthetic_config_for_rows(
        scenes, include_diary_metadata=True).backend.engine
    for engine in (default, legacy):
        engine.add_summaries({'body': {'summary': 'spectrometer'}})
        engine.qv = synthetic.retrieval_models('fake').dense.encode(['telescope calibration'])
    query = dict(text='telescope calibration', ts=datetime(2030, 5, 5, tzinfo=timezone.utc),
                 ignore_inferred_dates=True)
    current = default.run(query, ['diary'], None)
    previous = legacy.run(query, ['diary'], None)
    assert current['lanes']['diary'][0] == ['body']
    assert set(previous['lanes']['diary'][0]) == {'body', 'metadata'}
    assert current['lanes']['diary'][1] == previous['lanes']['diary'][1]
    assert current['cosines'] == previous['cosines']
    query['text'] = 'spectrometer'
    assert default.run(query, ['diary'], None)['lanes']['diary'][0] == ['body']
    for term in ('2030', '今天'):
        query['text'] = term
        assert default.run(query, ['diary'], None)['lanes']['diary'][0] == []
    query['text'] = '2030'
    assert legacy.run(query, ['diary'], None)['lanes']['diary'][0] == ['metadata']
    query['text'] = '今天'
    assert legacy.run(query, ['diary'], None)['lanes']['diary'][0] == []
