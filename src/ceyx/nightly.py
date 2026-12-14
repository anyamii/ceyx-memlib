"""Dispatch one configured nightly job, leaving calendar scheduling to the caller."""

import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from .settings import load_settings


def add_parser(subcommands):
    parser = subcommands.add_parser("nightly", help="Run one nightly job or print its schedule")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("job", nargs="?")
    choice.add_argument("--plan", action="store_true")
    parser.add_argument("--systemd", action="store_true",
                        help="Replace this process with the main command of a systemd job")
    parser.add_argument("--config", type=Path)
    return parser


def expand(value):
    return value.replace("{home}", str(Path.home()))


def run_step(step, *, cwd, env, umask, deadline, stop_timeout):
    if deadline <= monotonic():
        return "timeout", "killed", "TERM", 124
    argv = [expand(arg) for arg in step["argv"]]
    try:
        with subprocess.Popen(argv, cwd=cwd, env=env, umask=umask, start_new_session=True) as process:
            try:
                status = process.wait(timeout=max(0, deadline - monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=stop_timeout)
                except subprocess.TimeoutExpired:
                    pass
                except ProcessLookupError:
                    pass
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                return "timeout", "killed", "TERM", 124
    except OSError as exc:
        print(exc, file=sys.stderr)
        return "exit-code", "exited", "203", 203
    if status < 0:
        return "signal", "killed", signal.Signals(-status).name.removeprefix("SIG"), 128 - status
    return ("exit-code" if status else "success"), "exited", str(status), status


_ENV_VALUE = re.compile(r"""(?:[^'"\\#]|(?<!\s)(?<!^)#|\\.|'[^']*'|"(?:[^"\\]|\\.)*")*""")


def env_value(value):
    raw = _ENV_VALUE.match(value)
    if raw.end() < len(value) and value[raw.end()] != "#":
        raise ValueError("invalid quoted environment value")
    lexer = shlex.shlex(raw[0].strip(), posix=True)
    lexer.whitespace = ""
    lexer.commenters = ""
    return "".join(lexer)


def run_job(job, *, invoke=run_step):
    skip = job.get("skip_if_exists")
    if skip and Path(expand(skip)).exists():
        return 0
    env = dict(os.environ)
    env.setdefault("INVOCATION_ID", uuid4().hex)
    env.update({key: expand(value) for key, value in job.get("env", {}).items()})
    for filename in job.get("env_files", []):
        for line in Path(expand(filename)).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith(("#", ";")):
                key, value = line.split("=", 1)
                env[key.strip()] = env_value(value)
    options = dict(cwd=expand(job["cwd"]), umask=int(job.get("umask", "0077"), 8),
                   stop_timeout=job.get("stop_timeout_seconds", 90))
    deadline = monotonic() + job["timeout_seconds"]
    result, code, status, exit_code = "success", "exited", "0", 0
    for step in job["steps"]:
        result, code, status, exit_code = invoke(step, env=env, deadline=deadline, **options)
        if exit_code:
            if not step.get("ignore_failure") or result == "timeout":
                break
            result, code, status, exit_code = "success", "exited", "0", 0
    post_env = dict(env, SERVICE_RESULT=result, EXIT_CODE=code, EXIT_STATUS=status)
    for step in job.get("stop_steps", []):
        _, _, _, post_exit = invoke(step, env=post_env,
                                    deadline=monotonic() + job["timeout_seconds"], **options)
        if not exit_code and not step.get("ignore_failure"):
            exit_code = post_exit
    return exit_code


def dispatch(args, parser):
    try:
        jobs = load_settings("nightly.json", path=args.config).get("jobs", {})
        if args.plan:
            if args.systemd:
                parser.error("--systemd requires a job")
            print(json.dumps({"jobs": jobs}, indent=2, ensure_ascii=False))
            return 0
        if args.job not in jobs:
            parser.error(f"unknown nightly job {args.job!r}; choose from {', '.join(jobs)}")
        job = jobs[args.job]
        if args.systemd:
            # The unit already owns its condition, hooks, environment, timeout,
            # cgroup and overlapping starts. Preserve the original main PID.
            if not job["steps"] or not job["steps"][-1]["argv"] or not job["steps"][-1]["argv"][0]:
                parser.error("--systemd requires a nonempty main command")
            argv = [expand(arg) for arg in job["steps"][-1]["argv"]]
            os.execvp(argv[0], argv)
        locks = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        locks = locks / "ceyx" / "nightly"
        locks.mkdir(mode=0o700, parents=True, exist_ok=True)
        # A oneshot unit already coalesces overlapping starts of the same job.
        # Separate jobs keep their original concurrency and application locks.
        key = job.get("unit", args.job)
        if Path(key).name != key or key in ("", ".", ".."):
            parser.error("nightly job lock name must be a filename")
        with (locks / (key + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            return run_job(job)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
