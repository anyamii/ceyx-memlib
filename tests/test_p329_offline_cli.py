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
        assert len(grades) == 4
        assert all(row['passed'] and not row['delivered_without_answer'] for row in grades)
        assert [row['first'] for row in grades] == [True, True, False, False]
        assert [row['final'] for row in grades] == [True, True, False, False]


def test_demo_writes_actual_delivery_sidecar(monkeypatch, tmp_path, capsys):
    sidecar = tmp_path / 'sidecar.jsonl'
    monkeypatch.setattr('sys.argv', ['ceyx-demo', '--sidecar', str(sidecar), '--require-vector'])
    offline.demo_main()
    assert 'west dome' in capsys.readouterr().out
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
