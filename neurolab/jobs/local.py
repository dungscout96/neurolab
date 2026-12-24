"""Local scheduler: SLURM-like jobs on a machine without SLURM.

A job submitted to a non-SLURM cluster gets a numeric job id and a state
folder ``<state_dir>/<id>/`` on that machine:

    name        job name
    job.sh      the job script (preamble + command), like a SLURM batch script
    run.sh      the wrapper that waits, runs job.sh and records the outcome
    submitted   epoch seconds at submission
    pid         the wrapper's pid; the wrapper leads its own session
    reason      why the job is still PENDING (Dependency, Resources)
    started     epoch seconds when job.sh started
    ended       epoch seconds when it ended (or was cancelled)
    exit_code   job.sh's exit status
    time_limit  the limit in seconds, when one was set
    cancelled   present if the job was cancelled; holds the reason
    ntasks      array jobs only: number of tasks
    tasks/<i>/  array jobs only: started, ended, exit_code of task i

This gives what SLURM gives and a bare ``nohup`` does not: an exit code after
the process is gone, ids that are never reused, ``afterok`` dependencies, a
per-machine limit on concurrent jobs, time limits, array jobs and cancel.

The interface matches SLURM's: logs go to ``<log_dir>/<name>_<id>.out`` and
``.err`` (array task i: ``<name>_<id>_<i>``); array task i is addressed as
``<id>_<i>``; the job sees ``NEUROLAB_JOB_ID`` and, in an array,
``NEUROLAB_ARRAY_TASK_ID`` (SLURM jobs get the same two variables). An array
job is COMPLETED when every task exits 0 and FAILED otherwise; each task
also takes one of the machine's ``max_concurrent`` slots.

Everything runs over the cluster's ssh target, like the SLURM path.
"""

from __future__ import annotations

import secrets
import shlex
import time

from neurolab.jobs.config import ClusterConfig

# Exit status of coreutils `timeout` when the limit is hit.
TIMEOUT_EXIT = 124


def time_limit_seconds(limit: str | None) -> int | None:
    """SLURM time formats -> seconds: 'MM', 'MM:SS', 'HH:MM:SS', 'D-HH',
    'D-HH:MM', 'D-HH:MM:SS'. None or '' -> None."""
    if not limit:
        return None
    days = 0
    rest = limit
    if "-" in limit:
        d, rest = limit.split("-", 1)
        days = int(d)
        parts = [int(x) for x in rest.split(":")]
        h, m, s = (parts + [0, 0, 0])[:3]
    else:
        parts = [int(x) for x in rest.split(":")]
        if len(parts) == 1:
            h, m, s = 0, parts[0], 0
        elif len(parts) == 2:
            h, m, s = 0, parts[0], parts[1]
        else:
            h, m, s = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + s


def format_elapsed(seconds: float) -> str:
    """Seconds -> SLURM's elapsed format, '[D-]HH:MM:SS'."""
    seconds = max(int(seconds), 0)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:{s:02d}" if d else f"{h:02d}:{m:02d}:{s:02d}"


def parse_dependency(dependency: str) -> list[str]:
    """'afterok:1:2' (or 'afterok:1,afterok:2') -> ['1', '2']. Only afterok is
    supported: a job runs once every listed job has COMPLETED, and is
    cancelled as soon as one of them ends any other way."""
    ids: list[str] = []
    for part in filter(None, dependency.replace(",", " ").split()):
        kind, _, rest = part.partition(":")
        if kind != "afterok" or not rest:
            raise ValueError(
                f"local scheduler supports only 'afterok:<id>[:<id>...]' dependencies, got {part!r}"
            )
        for jid in rest.split(":"):
            if not jid.isdigit():
                raise ValueError(f"dependency job id must be numeric, got {jid!r}")
            ids.append(jid)
    return ids


def parse_array_spec(spec: str) -> tuple[list[int], int | None]:
    """SLURM --array syntax -> (task indices, max running or None):
    '0-23%4', '1,3,5-7', '0-10:2'."""
    body, _, limit = spec.partition("%")
    idx: list[int] = []
    for part in body.split(","):
        rng, _, step = part.partition(":")
        if "-" in rng:
            a, b = (int(x) for x in rng.split("-", 1))
            idx.extend(range(a, b + 1, int(step or 1)))
        else:
            idx.append(int(rng))
    if not idx:
        raise ValueError(f"empty array spec {spec!r}")
    return sorted(set(idx)), (int(limit) if limit else None)


def state_root(cluster: ClusterConfig) -> str:
    """The state folder as a shell word: a leading ~ becomes $HOME, so it
    expands inside double quotes."""
    root = cluster.local.state_dir.rstrip("/")
    if root == "~" or root.startswith("~/"):
        root = "$HOME" + root[1:]
    return root


def _log_base(job) -> str:
    """Log path without suffix; ${NEUROLAB_JOB_ID} is filled in on the remote."""
    log_dir = job.log_dir if job.log_dir.startswith("/") else f"{job.repo_path}/{job.log_dir}"
    return f"{log_dir}/{job.name}_${{NEUROLAB_JOB_ID}}"


def render_job_script(job, cluster: ClusterConfig) -> str:
    """The job script: the shared preamble, then the command, like the body
    of a SLURM batch script."""
    from neurolab.jobs.submit import _build_preamble

    return "\n".join([
        "#!/usr/bin/env bash",
        _build_preamble(job, cluster),
        "",
        'echo "=== Job $NEUROLAB_JOB_ID on $(hostname) at $(date) ==="',
        "",
        job.command,
        "rc=$?  # the job's exit status, not the echo's",
        "",
        'echo "=== Job $NEUROLAB_JOB_ID finished at $(date) (exit $rc) ==="',
        "exit $rc",
    ]) + "\n"


def render_wrapper(job, cluster: ClusterConfig) -> str:
    """run.sh: wait for dependencies, then run job.sh (once, or once per array
    task) in a free slot, and record the exit status."""
    deps = parse_dependency(job.dependency)
    limit = time_limit_seconds(job.time_limit or cluster.local.time_limit)
    max_jobs = int(cluster.local.max_concurrent)
    poll = int(cluster.local.poll_seconds)
    log = _log_base(job)
    run = 'bash "$J/job.sh"'
    if limit:
        # TERM at the limit, KILL a minute later if the job ignores TERM.
        run = f"timeout -s TERM -k 60 {limit} {run}"

    lines = [
        "#!/usr/bin/env bash",
        f"# neurolab local job: {job.name}",
        'J="$(cd "$(dirname "$0")" && pwd)"',
        'ROOT="$(dirname "$J")"',
        'export NEUROLAB_JOB_ID="$(basename "$J")"',
        'echo $$ > "$J/pid"',
        'cancel_with() { echo "$1" > "$J/cancelled"; date +%s > "$J/ended"; exit 0; }',
        # One flock per machine slot, held on fd 9 by the process running a
        # task, so a slot frees itself even if the task is killed.
        "take_slot() {",
    ]
    if max_jobs > 0:
        lines += [
            '  mkdir -p "$ROOT/.slots"',
            "  while :; do",
            f"    for s in $(seq 0 {max_jobs - 1}); do",
            '      exec 9>"$ROOT/.slots/$s.lock"',
            "      flock -n 9 && return 0",
            "      exec 9>&-",
            "    done",
            f"    sleep {poll}",
            "  done",
        ]
    else:
        lines.append("  true")
    lines += [
        "}",
        "free_slot() { exec 9>&- 2>/dev/null || true; }",
    ]
    if limit:
        lines.append(f'echo {limit} > "$J/time_limit"')
    if deps:
        lines += [
            'echo Dependency > "$J/reason"',
            f"for dep in {' '.join(deps)}; do",
            '  while [ ! -f "$ROOT/$dep/exit_code" ]; do',
            '    [ -d "$ROOT/$dep" ] || cancel_with DependencyNeverSatisfied',
            '    [ -f "$ROOT/$dep/cancelled" ] && cancel_with DependencyNeverSatisfied',
            '    if [ -f "$ROOT/$dep/pid" ] && ! kill -0 "$(cat "$ROOT/$dep/pid")" 2>/dev/null \\',
            '       && [ ! -f "$ROOT/$dep/exit_code" ]; then cancel_with DependencyNeverSatisfied; fi',
            f"    sleep {poll}",
            "  done",
            '  [ "$(cat "$ROOT/$dep/exit_code")" = 0 ] || cancel_with DependencyNeverSatisfied',
            "done",
        ]

    if not job.array_spec:
        lines += [
            'echo Resources > "$J/reason"',
            "take_slot",
            'rm -f "$J/reason"',
            f'mkdir -p "$(dirname "{log}")"',
            'date +%s > "$J/started"',
            f'{run} >> "{log}.out" 2>> "{log}.err"',
            "rc=$?",
            'date +%s > "$J/ended"',
            'echo $rc > "$J/exit_code"',
        ]
        return "\n".join(lines) + "\n"

    tasks, run_limit = parse_array_spec(job.array_spec)
    workers = min(run_limit or len(tasks), len(tasks))
    lines += [
        f'echo {len(tasks)} > "$J/ntasks"',
        'mkdir -p "$J/tasks"',
        f'mkdir -p "$(dirname "{log}")"',
        'rm -f "$J/reason"',
        'date +%s > "$J/started"',
        # Each worker claims the next unclaimed task (mkdir is atomic), so at
        # most `workers` tasks run at once, as with SLURM's --array=...%N.
        "worker() {",
        f"  for i in {' '.join(map(str, tasks))}; do",
        '    T="$J/tasks/$i"',
        '    mkdir "$T" 2>/dev/null || continue',
        "    take_slot",
        "    export NEUROLAB_ARRAY_TASK_ID=$i",
        '    date +%s > "$T/started"',
        f'    {run} >> "{log}_$i.out" 2>> "{log}_$i.err"',
        '    rc=$?; date +%s > "$T/ended"; echo $rc > "$T/exit_code"',
        "    free_slot",
        "  done",
        "}",
        f"for w in $(seq 1 {workers}); do worker & done",
        "wait",
        "rc=0",
        'for f in "$J"/tasks/*/exit_code; do [ "$(cat "$f")" = 0 ] || rc=1; done',
        'date +%s > "$J/ended"',
        'echo $rc > "$J/exit_code"',
    ]
    return "\n".join(lines) + "\n"


def render_submit(job, cluster: ClusterConfig) -> str:
    """The script piped to `ssh <target> bash -ls`: allocate an id, write
    job.sh and run.sh, start the wrapper detached, print the id."""
    parse_dependency(job.dependency)  # fail before touching the remote
    if job.array_spec:
        parse_array_spec(job.array_spec)
    eof = f"NEUROLAB_EOF_{secrets.token_hex(6)}"
    root = state_root(cluster)
    return "\n".join([
        "set -euo pipefail",
        f'ROOT="{root}"',
        'mkdir -p "$ROOT"',
        # Ids are microsecond timestamps; mkdir makes the claim atomic.
        'while :; do id=$(date +%s%N | cut -c1-16); mkdir "$ROOT/$id" 2>/dev/null && break; sleep 0.01; done',
        'J="$ROOT/$id"',
        f'echo {shlex.quote(job.name)} > "$J/name"',
        'date +%s > "$J/submitted"',
        f"cat > \"$J/job.sh\" <<'{eof}'",
        render_job_script(job, cluster) + eof,
        f"cat > \"$J/run.sh\" <<'{eof}'",
        render_wrapper(job, cluster) + eof,
        'setsid nohup bash "$J/run.sh" > /dev/null 2>&1 < /dev/null &',
        'echo "$id"',
    ]) + "\n"


def status_script(cluster: ClusterConfig, job_ids: list[str]) -> str:
    """One line per id: id|known|name|submitted|started|ended|exit_code|
    reason|cancelled|time_limit|alive|now|ntasks|done|failed|running.
    An id <job>_<i> reports array task i; known=0 means no such job."""
    root = state_root(cluster)
    ids = " ".join(shlex.quote(i) for i in job_ids)
    return "\n".join([
        f'ROOT="{root}"',
        'r() { [ -f "$1" ] && tr -d "\\n|" < "$1"; true; }',
        f"for id in {ids}; do",
        '  J="$ROOT/${id%%_*}"; T="$J"',
        '  case "$id" in *_*) T="$J/tasks/${id#*_}";; esac',
        '  if [ ! -d "$J" ]; then echo "$id|0"; continue; fi',
        '  alive=0; p=$(r "$J/pid"); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && alive=1',
        '  nd=0; nf=0; nr=0',
        '  if [ "$T" = "$J" ] && [ -d "$J/tasks" ]; then',
        '    for t in "$J"/tasks/*/; do',
        '      if [ -f "$t/exit_code" ]; then nd=$((nd+1)); [ "$(cat "$t/exit_code")" = 0 ] || nf=$((nf+1));',
        '      elif [ -f "$t/started" ]; then nr=$((nr+1)); fi',
        "    done",
        "  fi",
        '  [ "$T" = "$J" ] && rs=$(r "$J/reason") || rs=""',
        '  echo "$id|1|$(r "$J/name")|$(r "$J/submitted")|$(r "$T/started")|$(r "$T/ended")|'
        '$(r "$T/exit_code")|$rs|$(r "$J/cancelled")|$(r "$J/time_limit")|$alive|$(date +%s)|'
        '$(r "$J/ntasks")|$nd|$nf|$nr"',
        "done",
    ]) + "\n"


def parse_status_line(line: str, node: str = ""):
    """A status_script line -> JobStatus, or None for an unknown id."""
    from neurolab.jobs.monitor import JobState, JobStatus

    f = line.split("|")
    if len(f) < 2 or f[1] != "1":
        return None
    (jid, _, name, submitted, started, ended, exit_code, reason, cancelled,
     limit, alive, now, ntasks, n_done, n_failed, n_running) = (f + [""] * 16)[:16]
    now_s = int(now) if now else int(time.time())
    end_s = int(ended) if ended else now_s
    elapsed = format_elapsed(end_s - int(started)) if started else ""

    if exit_code == "0":
        state = JobState.COMPLETED  # finished before a racing cancel landed
    elif cancelled:
        state, reason = JobState.CANCELLED, cancelled
    elif exit_code != "":
        state = (JobState.TIMEOUT if exit_code == str(TIMEOUT_EXIT) and limit
                 else JobState.FAILED)
    elif alive == "1":
        state = JobState.RUNNING if started else JobState.PENDING
        if ntasks and started and "_" not in jid:
            reason = (f"tasks: {n_done or 0}/{ntasks} done, {n_running or 0} running, "
                      f"{n_failed or 0} failed")
    elif not started and not ended and submitted and now_s - int(submitted) < 30:
        # Just submitted: the wrapper may not have written its pid yet.
        state, reason = JobState.PENDING, reason or "Starting"
    else:
        # Gone without an exit status: killed outright, or the machine rebooted.
        state, reason = JobState.NODE_FAIL, "process gone without an exit status"
    return JobStatus(job_id=jid, name=name, state=state, elapsed=elapsed, node=node,
                     exit_code=exit_code, reason=reason)


def cancel_script(cluster: ClusterConfig, job_ids: list[str]) -> str:
    """Mark each unfinished job cancelled, then kill its whole session (the
    wrapper, `timeout` and the job, which `timeout` puts in its own group)."""
    root = state_root(cluster)
    ids = " ".join(shlex.quote(i) for i in job_ids)
    return "\n".join([
        f'ROOT="{root}"',
        f"for id in {ids}; do",
        '  J="$ROOT/$id"',
        '  [ -d "$J" ] || continue',
        '  [ -f "$J/exit_code" ] && continue',
        '  [ -f "$J/cancelled" ] || echo cancelled > "$J/cancelled"',
        '  [ -f "$J/ended" ] || date +%s > "$J/ended"',
        '  p=$(cat "$J/pid" 2>/dev/null || true)',
        '  [ -n "$p" ] && pkill -TERM -s "$p" 2>/dev/null',
        "done",
        "true",
    ]) + "\n"
