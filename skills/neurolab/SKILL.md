---
name: neurolab
description: >
  Submit, chain, monitor, cancel and debug experiment jobs on the lab's machines with the neurolab
  library: SLURM clusters (Expanse, Delta) and GPU workstations without SLURM (jamming, amusing).
  Use when a project imports neurolab or uses neurolab-* commands, or when the user mentions
  submitting or checking jobs, sbatch/SLURM, job arrays or sweeps, job logs or failures, switching
  between clusters, or running on Expanse, Delta, jamming or amusing.
---

# neurolab

neurolab pipes job scripts over SSH and returns a job id. There are two backends:
- **SLURM** (expanse, delta): sbatch, squeue and sacct.
- **Local scheduler** (jamming, amusing): neurolab's own scheduler on the workstation. Jobs survive the SSH session, wait for their dependencies, queue for a limited number of slots and enforce time limits.

The interface is the same for both. This file covers everyday use. Read a reference file only when you need its detail:
- [references/clusters.md](references/clusters.md): SSH setup, cluster profiles (built-in, custom, auto-detection), how env vars are merged, venv activation.
- [references/jobs.md](references/jobs.md): every `Job` field, the scripts and state folders behind SLURM and the local scheduler, the "one interface for both modes" table, branch checkout, sweeps, and monitoring and log details.

## Before you start

1. **SSH.** Expanse and Delta use 2FA through a ControlMaster socket. Check it with `ssh -O check delta`. If it is closed, ask the user to run `ssh delta` and don't retry in a loop. amusing is reached through a ProxyJump via jamming, set up in `~/.ssh/config`.
2. **Profiles.** Look at the profile with `get_cluster(name)`: its `paths`, `env_vars`, `conda_env` and its `slurm` or `local` defaults. Its `scheduler` is either `slurm` or `local`. `list_clusters()` gives every profile.
3. **Target.** Decide where jobs go with `target_cluster()`. Don't hard-code a cluster name.

## Choosing where jobs go

```python
from neurolab.jobs import target_cluster
t = target_cluster(default="delta", choices=["delta", "amusing"], scope=project_dir)
t.name, t.source          # "amusing", "/…/project/.neurolab-target"
```

Precedence, highest first:
1. `$NEUROLAB_TARGET`, for one command.
2. The nearest `.neurolab-target` at or above `scope`. It is written by `neurolab-target NAME [--scope DIR]` or `set_target_cluster(name, scope=DIR, choices=...)`, and removed by `neurolab-target --default` or `set_target_cluster(None, scope=DIR)`.
3. `default`.

An unknown name raises `ValueError`, and so does having no choice at all. `.neurolab-target` is a per-machine choice, so gitignore it. A loop that calls `target_cluster()` on each tick follows a switch while it runs.

`$NEUROLAB_CLUSTER` is a different variable: `auto_detect_cluster()` uses it to identify the machine you are on.

## Submitting

```python
from neurolab.jobs import Job
job = Job(
    name="train", cluster=t.name,
    repo_path="/abs/path/on/cluster", command="python train.py --lr 1e-4",
    venv="/abs/venv",          # "" = profile's conda_env; "__none__" = no activation
    branch="",                 # "" = use the checkout as is; else git checkout BRANCH
    env_vars={"WANDB_MODE": "offline"},
    time_limit="04:00:00",     # local scheduler enforces it too (TERM, KILL 60 s later)
    dependency="afterok:<id>", # local scheduler: afterok only, ids from the same machine
    array_spec="0-9%2",        # task id in $NEUROLAB_ARRAY_TASK_ID; address task i as "<id>_<i>"
)
print(job.submit(dry_run=True))   # preview first
job_id = job.submit()
```

- `gpus`, `partition`, `account`, `cpus_per_task` and `mem_gb` apply only on SLURM. The local scheduler ignores them.
- Logs go to `<repo_path>/<log_dir>/<name>_<id>.out` and `.err`, or `<name>_<id>_<i>.out` for an array task.
- Inside the job, read `NEUROLAB_JOB_ID` and `NEUROLAB_ARRAY_TASK_ID`. Never read `SLURM_*`: the local scheduler does not set them.
- The job's exit status is the command's exit status.
- For parameter grids, use `SweepConfig(base=job, command_template="python train.py lr={lr}", parameters={"lr": [...]}, max_concurrent=4)`. Call `.submit()` or `submit_sweep(sweep)` to get one array job on any cluster. `generate_sweep_script(sweep)` gives the script.

## Monitoring, cancelling, logs

Always pass the cluster. The default is `expanse`, and ids only mean something on the cluster that issued them.

```python
from neurolab.jobs import monitor_jobs, wait_for_jobs, cancel_jobs, get_logs, tail_logs, JobState
s = monitor_jobs([job_id], cluster=t.name)[0]       # JobStatus: state, elapsed, exit_code, reason
final = wait_for_jobs([job_id], cluster=t.name, poll_interval=30, timeout=None)
cancel_jobs([job_id], cluster=t.name)               # local: cancel a whole array, not one task
logs = get_logs(job_id, cluster=t.name, repo_path=job.repo_path)   # LogResult
logs.tail(30); logs.errors(); logs.search(r"CUDA out of memory")
tail_logs(job_id, cluster=t.name, n_lines=50, repo_path=job.repo_path)
```

`JobState` uses SLURM's names in both modes: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL, OUT_OF_MEMORY and UNKNOWN.
- A job whose `afterok` dependency fails is CANCELLED with reason `DependencyNeverSatisfied`.
- NODE_FAIL on a workstation means the process is gone without an exit code, for example after a reboot.
- UNKNOWN means the cluster has no record of that id. Check that you used the right cluster.

For ad-hoc commands, use `ssh_run(cluster, "nvidia-smi")`. It returns a `CompletedProcess`.

## Other public names

| Name | What it is |
|---|---|
| `ClusterConfig` | what `get_cluster()` returns. Its fields are `scheduler`, `ssh_alias`, `paths` (a `ClusterPaths`), `slurm` (a `SlurmDefaults`), `local` (a `LocalDefaults`), `env_vars`, `conda_env` and `modules` |
| `LocalDefaults` | the local scheduler's settings: `state_dir`, `max_concurrent` (0 means no limit), `time_limit` and `poll_seconds` |
| `EnvironmentManager(cfg)` | for code that runs on the cluster itself: `.apply()` exports the profile's env vars, `.validate()` checks its paths, `.ensure_dirs()` creates them. `EnvironmentManager.from_auto_detect()` picks the profile for the current machine |
| `LogEntry` | one line found by `LogResult.search()` or `.errors()`, with fields `line`, `line_number`, `source` and `level` |

## Command line

```bash
neurolab-target [NAME] [--default] [--scope DIR]
neurolab-submit --name N --cluster C --repo DIR --command "CMD" [--venv V] [--branch B] [--time HH:MM:SS] \
                [--gpus G] [--after afterok:ID] [--array 0-9%2] [--env K=V ...] [--dry-run]
neurolab-status ID... --cluster C
neurolab-logs ID --cluster C --repo DIR [--log-dir logs] [--tail N] [--errors]
neurolab-cancel ID... --cluster C
```

## Debugging a failed job

1. Run `monitor_jobs` and read `state`, `exit_code` and `reason`. TIMEOUT and OUT_OF_MEMORY say what to change.
2. Run `get_logs(...).errors()`. If you see `ModuleNotFoundError`, the wrong environment was activated: check `venv` and the activation lines at the top of the `.out` log.
3. A wrong data or cache path means a missing env var. Compare `get_cluster(name).env_vars` with what the job needs.
4. Check that `repo_path` is the path on the cluster, not your local one. With `branch` set, the job checks that branch out.
5. Re-check the script with `job.submit(dry_run=True)`.

## Adding a machine

See "Custom Profiles" in [references/clusters.md](references/clusters.md). In short: add `neurolab/jobs/profiles/<name>.yaml` (see `amusing.yaml` and `delta.yaml`), or call `register_cluster_profile(path)` for a profile kept in the project.
- Set `scheduler: slurm` with a `slurm:` block, or `scheduler: local` with `local: {state_dir, max_concurrent}`.
- Also give `ssh_alias`, `paths`, `env_vars` and `hostname_patterns`.
- Unknown keys under `local:` raise an error.
