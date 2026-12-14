import argparse
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("memlib") is not None:
    from memlib import nightly
else:
    from ceyx import nightly


@pytest.mark.parametrize("timed_out", [False, True])
def test_ignored_last_step_and_stop_environment(tmp_path, timed_out):
    config = tmp_path / "settings.env"
    config.write_text('SPACES="  " # note\nLABEL="a # b" # note\nPLAIN=two  words # note\n')
    main = dict(argv=["main"], ignore_failure=True)
    stop = dict(argv=["stop"])

    def invoke(step, *, env, **kwargs):
        assert (env["SPACES"], env["LABEL"], env["PLAIN"]) == ("  ", "a # b", "two  words")
        if step == main:
            return ("timeout", "killed", "TERM", 124) if timed_out else ("exit-code", "exited", "1", 1)
        expected = ("timeout", "killed", "TERM") if timed_out else ("success", "exited", "0")
        assert tuple(env[key] for key in ("SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS")) == expected
        return "success", "exited", "0", 0

    job = dict(cwd=str(tmp_path), timeout_seconds=10, steps=[main], stop_steps=[stop],
               env_files=[str(config)])
    assert nightly.run_job(job, invoke=invoke) == (124 if timed_out else 0)


@pytest.mark.parametrize("steps", [[], [{"argv": []}], [{"argv": ["ceyx-exam"]}]])
def test_systemd_main_command(monkeypatch, steps, capsys):
    def execvp(command, argv):
        assert (command, argv) == ("ceyx-exam", ["ceyx-exam"])
        raise SystemExit(0)

    monkeypatch.setattr(nightly, "load_settings", lambda *a, **kw: {"jobs": {"exam": {"steps": steps}}})
    monkeypatch.setattr(nightly.os, "execvp", execvp)
    with pytest.raises(SystemExit) as exited:
        nightly.dispatch(SimpleNamespace(job="exam", systemd=True, plan=False, config=None),
                         argparse.ArgumentParser())
    if steps and steps[0]["argv"]:
        assert exited.value.code == 0
    else:
        assert exited.value.code == 2
        assert "nonempty main command" in capsys.readouterr().err


def test_environment_hash_requires_whitespace_or_start():
    assert nightly.env_value("foo#bar # note") == "foo#bar"
    assert nightly.env_value("https://example.com/#frag") == "https://example.com/#frag"
    assert nightly.env_value("# note") == ""
