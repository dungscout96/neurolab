"""Job monitoring.

Provides real-time job status tracking, completion detection, and
batch monitoring utilities. All queries run via SSH using the
cluster's ssh_target.

For SLURM clusters: uses squeue (active) and sacct (completed).
For non-SLURM clusters: reads the local scheduler's state folders
(neurolab/jobs/local.py). Either way, ids are job ids, '<id>_<i>' is task i
of an array job, and states use SLURM's names.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from neurolab.jobs.config import ClusterConfig, get_cluster
from neurolab.jobs.submit import ssh_run


class JobState(str, Enum):
    """Job states, SLURM's names, for SLURM and local jobs alike."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    NODE_FAIL = "NODE_FAIL"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    UNKNOWN = "UNKNOWN"

    @property
    def is_terminal(self) -> bool:
        return self in {
            JobState.COMPLETED,
            JobState.FAILED,
            JobState.CANCELLED,
            JobState.TIMEOUT,
            JobState.NODE_FAIL,
            JobState.OUT_OF_MEMORY,
        }

    @property
    def is_success(self) -> bool:
        return self == JobState.COMPLETED


@dataclass
class JobStatus:
    """Status information for a job (SLURM or local scheduler)."""

    job_id: str
    name: str
    state: JobState
    partition: str = ""
    elapsed: str = ""
    node: str = ""
    exit_code: str = ""
    reason: str = ""

    @property
    def is_done(self) -> bool:
        return self.state.is_terminal

    @property
    def is_success(self) -> bool:
        return self.state.is_success


def _parse_job_state(state_str: str) -> JobState:
    """Parse a SLURM state string to JobState enum."""
    base = state_str.split()[0].upper()
    try:
        return JobState(base)
    except ValueError:
        return JobState.UNKNOWN


def monitor_jobs(
    job_ids: list[str],
    cluster: str = "expanse",
) -> list[JobStatus]:
    """Get the current status of one or more jobs.

    Automatically picks the right monitoring strategy:
    - SLURM clusters: squeue/sacct
    - Non-SLURM clusters: the local scheduler's state folders

    Args:
        job_ids: Job ids as returned by Job.submit() ('<id>_<i>' for array task i).
        cluster: Cluster name.

    Returns:
        List of JobStatus objects.
    """
    cfg = get_cluster(cluster)

    if cfg.is_hpc:
        return _monitor_slurm(job_ids, cfg)
    else:
        return _monitor_local(job_ids, cfg)


# ── SLURM monitoring ────────────────────────────────────────────────


def _monitor_slurm(job_ids: list[str], cfg: ClusterConfig) -> list[JobStatus]:
    """Monitor SLURM jobs via squeue/sacct."""
    results: list[JobStatus] = []

    for job_id in job_ids:
        status = _check_squeue(job_id, cfg)
        if status is None:
            status = _check_sacct(job_id, cfg)
        if status is None:
            status = JobStatus(job_id=job_id, name="", state=JobState.UNKNOWN)
        results.append(status)

    return results


def _check_squeue(job_id: str, cluster: ClusterConfig) -> JobStatus | None:
    """Check squeue for an active job."""
    cmd = f"squeue -j {job_id} --noheader --format='%i|%j|%T|%P|%M|%N|%r'"
    result = ssh_run(cluster, cmd, check=False)
    output = result.stdout.strip()
    if not output:
        return None

    parts = output.split("|")
    if len(parts) < 7:
        return None

    return JobStatus(
        job_id=parts[0].strip(),
        name=parts[1].strip(),
        state=_parse_job_state(parts[2].strip()),
        partition=parts[3].strip(),
        elapsed=parts[4].strip(),
        node=parts[5].strip(),
        reason=parts[6].strip(),
    )


def _check_sacct(job_id: str, cluster: ClusterConfig) -> JobStatus | None:
    """Check sacct for a completed job."""
    cmd = (
        f"sacct -j {job_id} --noheader --parsable2 "
        f"--format=JobID,JobName,State,Partition,Elapsed,NodeList,ExitCode"
    )
    result = ssh_run(cluster, cmd, check=False)
    output = result.stdout.strip()
    if not output:
        return None

    for line in output.strip().split("\n"):
        parts = line.split("|")
        if (
            len(parts) >= 7
            and not parts[0].endswith(".batch")
            and not parts[0].endswith(".extern")
        ):
            return JobStatus(
                job_id=parts[0].strip(),
                name=parts[1].strip(),
                state=_parse_job_state(parts[2].strip()),
                partition=parts[3].strip(),
                elapsed=parts[4].strip(),
                node=parts[5].strip(),
                exit_code=parts[6].strip(),
            )
    return None


# ── PID-based monitoring (non-SLURM) ────────────────────────────────


def _monitor_local(job_ids: list[str], cfg: ClusterConfig) -> list[JobStatus]:
    """Jobs of the local scheduler (neurolab/jobs/local.py)."""
    from neurolab.jobs.local import parse_status_line, status_script

    if not job_ids:
        return []
    result = ssh_run(cfg, "bash -s", stdin=status_script(cfg, job_ids), check=False, timeout=30)
    known: dict[str, JobStatus] = {}
    for line in result.stdout.strip().splitlines():
        st = parse_status_line(line, node=cfg.name)
        if st is not None:
            known[st.job_id] = st
    return [known.get(j) or JobStatus(job_id=j, name="", state=JobState.UNKNOWN,
                                      node=cfg.name, reason="no such job on this machine")
            for j in job_ids]


def cancel_jobs(job_ids: list[str], cluster: str = "expanse") -> None:
    """Cancel jobs: scancel on SLURM clusters; on others, mark each job
    cancelled and kill it (a job waiting on it is then cancelled too).
    Cancelling one task of a local array ('<id>_<i>') is not supported:
    cancel the whole array."""
    if not job_ids:
        return
    cfg = get_cluster(cluster)
    if cfg.is_hpc:
        ssh_run(cfg, "scancel " + " ".join(job_ids), check=False)
    else:
        from neurolab.jobs.local import cancel_script

        tasks = [j for j in job_ids if "_" in j]
        if tasks:
            raise ValueError(f"local arrays are cancelled as a whole; got task ids {tasks}")
        ssh_run(cfg, "bash -s", stdin=cancel_script(cfg, job_ids), check=False, timeout=30)


def wait_for_jobs(
    job_ids: list[str],
    cluster: str = "expanse",
    poll_interval: int = 30,
    timeout: int | None = None,
    on_update: Callable[[list[JobStatus]], None] | None = None,
) -> list[JobStatus]:
    """Wait for all jobs to reach a terminal state.

    Polls at regular intervals until all jobs complete,
    fail, or the timeout is reached. Works for both SLURM
    and PID-based jobs.

    Args:
        job_ids: Job ids as returned by Job.submit().
        cluster: Cluster name.
        poll_interval: Seconds between polls.
        timeout: Maximum seconds to wait. None for no limit.
        on_update: Optional callback invoked after each poll with current statuses.

    Returns:
        Final list of JobStatus objects.

    Raises:
        TimeoutError: If timeout is reached before all jobs finish.
    """
    start = time.time()

    while True:
        statuses = monitor_jobs(job_ids, cluster=cluster)

        if on_update:
            on_update(statuses)

        if all(s.is_done for s in statuses):
            return statuses

        if timeout and (time.time() - start) > timeout:
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for jobs: "
                + ", ".join(s.job_id for s in statuses if not s.is_done)
            )

        time.sleep(poll_interval)
