"""Tests for the local (non-SLURM) scheduler, neurolab/jobs/local.py.

These cover rendering and state parsing. Running the scripts needs Linux
(setsid, flock, GNU date and timeout); that is checked end to end on a
real machine, not here.
"""

import pytest

from neurolab.jobs import Job, JobState, get_cluster
from neurolab.jobs.local import (
    format_elapsed,
    parse_dependency,
    parse_status_line,
    render_submit,
    render_wrapper,
    state_root,
    time_limit_seconds,
)


@pytest.mark.parametrize("limit,secs", [
    (None, None), ("", None), ("30", 1800), ("05:30", 330), ("04:00:00", 14400),
    ("1-02", 93600), ("1-02:03", 93780), ("2-00:00:10", 172810),
])
def test_time_limit_seconds(limit, secs):
    assert time_limit_seconds(limit) == secs


@pytest.mark.parametrize("secs,out", [(0, "00:00:00"), (3661, "01:01:01"), (90061, "1-01:01:01")])
def test_format_elapsed(secs, out):
    assert format_elapsed(secs) == out


def test_parse_dependency():
    assert parse_dependency("") == []
    assert parse_dependency("afterok:11:22") == ["11", "22"]
    assert parse_dependency("afterok:11,afterok:22") == ["11", "22"]
    for bad in ("afterany:11", "afterok:", "afterok:abc", "11"):
        with pytest.raises(ValueError):
            parse_dependency(bad)


def test_state_root_expands_home():
    cfg = get_cluster("jamming")
    assert state_root(cfg) == "$HOME/.neurolab/jobs"
    assert get_cluster("amusing").local.state_dir == "/mnt/win2/dtyoung/.neurolab/jobs"


def test_amusing_profile_runs_one_job_at_a_time():
    assert get_cluster("amusing").local.max_concurrent == 1
    assert get_cluster("jamming").local.max_concurrent == 0


def _job(command="echo hi", **kw):
    return Job(name="t", cluster="amusing", repo_path="/repo", command=command,
               venv="__none__", branch="", **kw)


def test_wrapper_slots_dependencies_and_limit():
    cfg = get_cluster("amusing")
    w = render_wrapper(_job(dependency="afterok:111:222", time_limit="00:01:00"), cfg)
    assert "for dep in 111 222; do" in w
    assert "DependencyNeverSatisfied" in w
    assert "flock -n 9" in w and "seq 0 0" in w
    assert "timeout -s TERM -k 60 60 bash" in w
    assert '/repo/logs/t_${NEUROLAB_JOB_ID}.out' in w


def test_wrapper_without_extras():
    w = render_wrapper(_job(), get_cluster("jamming"))
    assert "flock" not in w and "timeout" not in w and "for dep" not in w


def test_submit_rejects_arrays_and_other_dependencies():
    cfg = get_cluster("amusing")
    with pytest.raises(ValueError):
        render_submit(_job(array_spec="0-3"), cfg)
    with pytest.raises(ValueError):
        render_submit(_job(dependency="afterany:1"), cfg)


def test_submit_quotes_the_command_verbatim():
    cmd = "echo \"it's $HOME\"\nexit 0"
    s = render_submit(_job(command=cmd), get_cluster("amusing"))
    assert cmd in s  # inside a quoted heredoc, so nothing is expanded at submit time
    assert "<<'NEUROLAB_EOF_" in s


def _line(**f):
    d = dict(id="1", known="1", name="t", submitted="1000", started="", ended="", exit_code="",
             reason="", cancelled="", time_limit="", alive="0", now="2000")
    d.update(f)
    return "|".join(d.values())


@pytest.mark.parametrize("fields,state,reason", [
    (dict(started="1000", ended="1100", exit_code="0"), JobState.COMPLETED, ""),
    (dict(started="1000", ended="1100", exit_code="3"), JobState.FAILED, ""),
    (dict(started="1000", ended="1100", exit_code="124", time_limit="100"), JobState.TIMEOUT, ""),
    (dict(started="1000", ended="1100", exit_code="124"), JobState.FAILED, ""),
    (dict(cancelled="DependencyNeverSatisfied", ended="1100"), JobState.CANCELLED, "DependencyNeverSatisfied"),
    (dict(started="1000", ended="1100", exit_code="0", cancelled="cancelled"), JobState.COMPLETED, ""),
    (dict(alive="1", reason="Resources"), JobState.PENDING, "Resources"),
    (dict(alive="1", started="1500"), JobState.RUNNING, ""),
    (dict(submitted="1990"), JobState.PENDING, "Starting"),
    (dict(started="1500"), JobState.NODE_FAIL, "process gone without an exit status"),
])
def test_parse_status_line(fields, state, reason):
    st = parse_status_line(_line(**fields))
    assert st.state == state
    assert st.reason == reason


def test_parse_status_line_elapsed_and_unknown():
    assert parse_status_line(_line(started="1000", ended="4661", exit_code="0")).elapsed == "01:01:01"
    assert parse_status_line(_line(alive="1", started="1000")).elapsed == "00:16:40"
    assert parse_status_line(_line(alive="1")).elapsed == ""
    assert parse_status_line("12345|0") is None
