"""Which cluster to send jobs to, chosen without editing project files.

A project names a default target cluster; a user overrides it per command
or per project folder, the same way in every project:

    NEUROLAB_TARGET=amusing python run.py   # this command only
    neurolab-target amusing                 # this folder (and below) until changed
    neurolab-target --default               # back to the project's default
    neurolab-target                         # show the target and where it comes from

Precedence, highest first:
1. ``$NEUROLAB_TARGET``.
2. The nearest ``.neurolab-target`` file, looking in the project folder and
   then its parents (so one at a repository root covers every study in it,
   and one in a study folder overrides it). ``neurolab-target`` writes it.
3. The default the project passes to :func:`target_cluster`.

The file is re-read on every call, so a long-running process (a job loop)
follows a change at its next call. Keep ``.neurolab-target`` out of git: it
is a per-machine choice.

This is about where jobs *go*. Which machine the code runs *on* is
:func:`neurolab.jobs.auto_detect_cluster` (``$NEUROLAB_CLUSTER``).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from neurolab.jobs.config import get_cluster

TARGET_ENV = "NEUROLAB_TARGET"
TARGET_FILE = ".neurolab-target"


@dataclass(frozen=True)
class Target:
    """The chosen target cluster and where the choice came from."""

    name: str
    source: str
    """'$NEUROLAB_TARGET', the path of the .neurolab-target file, or 'default'."""

    def __str__(self) -> str:
        return f"{self.name} (from {self.source})"


def _validate(name: str, choices: Iterable[str] | None, origin: str) -> str:
    name = name.strip()
    if choices is not None:
        allowed = sorted(choices)
        if name not in allowed:
            raise ValueError(f"target cluster {name!r} from {origin} is not one of {allowed}")
    else:
        try:
            get_cluster(name)
        except Exception as exc:  # noqa: BLE001 - unknown profile
            raise ValueError(f"target cluster {name!r} from {origin}: {exc}") from exc
    return name


def target_file(scope: str | Path | None = None) -> Path | None:
    """The nearest .neurolab-target at or above *scope* (default: cwd)."""
    here = Path(scope or os.getcwd()).resolve()
    for d in (here, *here.parents):
        f = d / TARGET_FILE
        if f.is_file():
            return f
    return None


def target_cluster(
    default: str | None = None,
    choices: Iterable[str] | None = None,
    scope: str | Path | None = None,
) -> Target:
    """Resolve the target cluster (see the module docstring for precedence).

    Args:
        default: The project's own choice, used when nothing overrides it.
        choices: Allowed names (e.g. the clusters a project is configured
            for). If None, any registered neurolab profile is allowed.
        scope: The project folder the .neurolab-target search starts from
            (default: the current directory).

    Raises:
        ValueError: if the chosen name is not allowed, or nothing chooses one.
    """
    choices = None if choices is None else list(choices)
    env = os.environ.get(TARGET_ENV, "").strip()
    if env:
        return Target(_validate(env, choices, f"${TARGET_ENV}"), f"${TARGET_ENV}")
    f = target_file(scope)
    if f is not None:
        name = f.read_text().strip()
        if name:
            return Target(_validate(name, choices, str(f)), str(f))
    if default:
        return Target(_validate(default, choices, "the project default"), "default")
    raise ValueError(
        f"no target cluster: set ${TARGET_ENV}, run `neurolab-target NAME`, or pass a default"
    )


def set_target_cluster(
    name: str | None,
    scope: str | Path | None = None,
    choices: Iterable[str] | None = None,
) -> Path:
    """Write (or, with name=None, remove) the .neurolab-target file in *scope*
    (default: cwd). Returns the file's path. Only this file is touched, so it
    is safe while another process is running jobs from the same folder."""
    f = Path(scope or os.getcwd()).resolve() / TARGET_FILE
    if name is None:
        f.unlink(missing_ok=True)
        return f
    name = _validate(name, None if choices is None else list(choices), "the argument")
    f.write_text(name + "\n")
    return f
