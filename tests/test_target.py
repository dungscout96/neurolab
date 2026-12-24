"""Tests for choosing the target cluster (neurolab/jobs/target.py)."""

import pytest

from neurolab.jobs import set_target_cluster, target_cluster
from neurolab.jobs.target import TARGET_ENV, TARGET_FILE


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv(TARGET_ENV, raising=False)


def test_default_then_file_then_env(tmp_path, monkeypatch):
    assert target_cluster("delta", scope=tmp_path).name == "delta"
    assert target_cluster("delta", scope=tmp_path).source == "default"
    f = set_target_cluster("amusing", scope=tmp_path)
    assert f == tmp_path.resolve() / TARGET_FILE and f.read_text() == "amusing\n"
    t = target_cluster("delta", scope=tmp_path)
    assert (t.name, t.source) == ("amusing", str(f))
    monkeypatch.setenv(TARGET_ENV, "expanse")
    assert target_cluster("delta", scope=tmp_path).name == "expanse"
    assert str(target_cluster("delta", scope=tmp_path)) == "expanse (from $NEUROLAB_TARGET)"


def test_nearest_file_wins(tmp_path):
    study = tmp_path / "experiments" / "study"
    study.mkdir(parents=True)
    set_target_cluster("delta", scope=tmp_path)            # repo-wide
    assert target_cluster("expanse", scope=study).name == "delta"
    set_target_cluster("amusing", scope=study)             # this study only
    assert target_cluster("expanse", scope=study).name == "amusing"
    assert target_cluster("expanse", scope=tmp_path).name == "delta"
    set_target_cluster(None, scope=study)                  # --default
    assert target_cluster("expanse", scope=study).name == "delta"


def test_validation(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        set_target_cluster("nowhere", scope=tmp_path)      # not a profile
    with pytest.raises(ValueError):
        set_target_cluster("expanse", scope=tmp_path, choices=["delta", "amusing"])
    monkeypatch.setenv(TARGET_ENV, "expanse")
    with pytest.raises(ValueError):
        target_cluster("delta", choices=["delta", "amusing"], scope=tmp_path)
    monkeypatch.delenv(TARGET_ENV)
    with pytest.raises(ValueError):
        target_cluster(scope=tmp_path)                     # nothing chooses one


def test_followed_on_every_call(tmp_path):
    """A loop that calls target_cluster() each tick follows a change."""
    seen = [target_cluster("delta", scope=tmp_path).name]
    set_target_cluster("amusing", scope=tmp_path)          # e.g. from another terminal
    seen.append(target_cluster("delta", scope=tmp_path).name)
    assert seen == ["delta", "amusing"]
