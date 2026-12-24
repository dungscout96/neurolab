# Jobs: fields, schedulers, sweeps, monitoring, logs

Read this for the full list of `Job` fields, what the SLURM and local schedulers do on the cluster, sweeps, and the details of monitoring and logs.

## The Job Dataclass

Every job is defined with a `Job`:

```python
from neurolab.jobs import Job

job = Job(
    name="train_labram_lora",          # job name + log file prefix
    cluster="expanse",                  # which cluster profile to use
    repo_path="/expanse/projects/nemar/dtyoung/OpenEEG-Bench",  # remote repo
    command="python scripts/train.py adapter=lora model=labram", # entry point
)
```

### Required Fields

| Field | Description |
|-------|-------------|
| `name` | Job name (used for SLURM `--job-name` and log filenames) |
| `cluster` | Cluster profile name (`"expanse"`, `"delta"`, `"jamming"`, etc.) |
| `repo_path` | Absolute path to the project repo on the remote system |
| `command` | The command to run (e.g. `"python scripts/train.py --lr 1e-4"`) |

### Optional Fields

| Field | Default | Description |
|-------|---------|-------------|
| `branch` | `"main"` | Git branch to checkout before running. Set to `""` to skip. |
| `venv` | `""` | Path to conda/venv on remote. Empty = use cluster default. `"__none__"` = skip activation. |
| `env_vars` | `{}` | Extra env vars to export. Merged with cluster profile defaults (job wins on conflicts). |
| `time_limit` | cluster default | Wall clock limit (e.g. `"04:00:00"`) |
| `gpus` | `1` | Number of GPUs |
| `partition` | cluster default | SLURM partition override |
| `cpus_per_task` | cluster default | CPUs per task |
| `mem_gb` | cluster default | Memory in GB |
| `log_dir` | `"logs"` | Log directory (relative to `repo_path`) |
| `array_spec` | `""` | SLURM array spec (e.g. `"0-23%4"`) |
| `dependency` | `""` | SLURM dependency (e.g. `"afterok:12345"`) |

## What Happens on the Cluster

When you call `job.submit()`, the following sequence executes on the remote system:

**For SLURM clusters (Expanse, Delta):**

The script is piped to `ssh expanse sbatch` via stdin. SLURM queues it and returns a job ID.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=train_labram_lora
#SBATCH --partition=gpu-shared
#SBATCH --account=ddp483
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/train_labram_lora_%j.out
#SBATCH --error=logs/train_labram_lora_%j.err

cd /expanse/projects/nemar/dtyoung/OpenEEG-Bench
git checkout main
git pull --ff-only 2>/dev/null || true
module purge
module load gpu
module load cuda12.2/toolkit/12.2.2
source activate /expanse/projects/nemar/dtyoung/conda_envs/neurolab
export HF_HOME="/expanse/projects/nemar/dtyoung/huggingface_cache"
export MNE_DATA="/expanse/projects/nemar/dtyoung/mne_data"
export WANDB_MODE="offline"

mkdir -p logs

echo "=== Job $SLURM_JOB_ID on $(hostname) at $(date) ==="

python scripts/train.py adapter=lora model=labram

echo "=== Job $SLURM_JOB_ID finished at $(date) ==="
```

**For non-SLURM clusters (jamming, amusing): the local scheduler**

The submission script is piped to `ssh <target> bash -ls`. It does not run the job itself; it hands it to neurolab's local scheduler (`neurolab/jobs/local.py`), which behaves like a small SLURM:

1. It claims a numeric job id (a microsecond timestamp, so ids are never reused) and creates the job's state folder, `<local.state_dir>/<id>/`.
2. It writes `job.sh` there: the same preamble and command a SLURM batch script would contain.
3. It starts `run.sh`, a wrapper, with `setsid nohup`, so the job survives the SSH session. It then prints the id.

The wrapper then does the following:
- It waits for every `afterok` dependency to complete. If one fails, is cancelled or disappears, the job is cancelled with reason `DependencyNeverSatisfied`, as in SLURM.
- It waits for a free slot when the profile limits concurrent jobs.
- It runs `job.sh` under `timeout` when there is a time limit.
- It records `started`, `ended` and `exit_code` in the state folder.

Logs go to `<log_dir>/<name>_<id>.out` and `.err`, the same names as on SLURM.

| State | Meaning |
|---|---|
| `PENDING` | Waiting; `reason` is `Dependency` or `Resources` (no free slot) |
| `RUNNING` | `job.sh` is running |
| `COMPLETED` / `FAILED` | Exit code 0 / non-zero, read from the state folder after the process is gone |
| `TIMEOUT` | Killed at the time limit |
| `CANCELLED` | `cancel_jobs`, or an `afterok` dependency that did not complete |
| `NODE_FAIL` | The process is gone without an exit code, e.g. after a reboot |

Profiles configure the scheduler under `local:`. All keys are optional:

```yaml
local:
  state_dir: /mnt/win2/dtyoung/.neurolab/jobs  # default ~/.neurolab/jobs
  max_concurrent: 1        # jobs at once on this machine; 0 (default) = no limit
  time_limit: "04:00:00"   # default limit; Job.time_limit overrides; none by default
  poll_seconds: 10         # how often waiting jobs re-check
```

## One interface for both modes

Code written against neurolab does not need to know whether a cluster has SLURM:

| | SLURM | Local scheduler |
|---|---|---|
| `Job.submit()` returns | job id | job id (numeric, never reused) |
| Job sees | `NEUROLAB_JOB_ID` (plus SLURM's own variables) | `NEUROLAB_JOB_ID` |
| Array task sees | `NEUROLAB_ARRAY_TASK_ID` | `NEUROLAB_ARRAY_TASK_ID` |
| Array task i is | `<id>_<i>` | `<id>_<i>` |
| Logs | `<name>_<id>.out`, array task `<name>_<id>_<i>.out` | same |
| Exit status | the command's (not the final echo's) | same |
| Status, cancel, logs | `monitor_jobs`, `cancel_jobs`, `get_logs`; `neurolab-status`, `neurolab-cancel`, `neurolab-logs` | same |
| `SweepConfig.submit()` | one SLURM array job | one local array job |

What the local scheduler does not do: dependency types other than `afterok`; cancelling a single task of an array (cancel the whole array); and GPU, CPU or memory requests, which it ignores because nothing would enforce them. Each job or array task takes one of the machine's `local.max_concurrent` slots. The local scheduler does not set `SLURM_*` variables, because libraries such as PyTorch Lightning read them to decide they run under SLURM.

Ids are job ids only: a bare PID, as older neurolab versions returned, reports `UNKNOWN`.

## Git Branch Management

By default, every job does:

```bash
git checkout main
git pull --ff-only 2>/dev/null || true
```

Customize with the `branch` field:

```python
# Use a feature branch
job = Job(..., branch="feature/new-adapter")

# Skip branch management entirely (use whatever's checked out)
job = Job(..., branch="")
```

The `git pull --ff-only` silently skips if the branch is already up to date or the repo has no remote configured.

## Parameter Sweeps

`SweepConfig` generates SLURM array jobs from a parameter grid:

```python
from neurolab.jobs import Job, SweepConfig

base = Job(
    name="adapter_sweep",
    cluster="expanse",
    repo_path="/expanse/projects/nemar/dtyoung/OpenEEG-Bench",
    command="",  # overridden by command_template
    venv="/expanse/projects/nemar/dtyoung/conda_envs/adapter-finetuning",
)

sweep = SweepConfig(
    base=base,
    command_template="python scripts/train.py adapter={adapter} model={model}",
    parameters={
        "adapter": ["lora", "ia3", "dora"],
        "model": ["labram", "eegpt"],
    },
    max_concurrent=4,
)

print(f"Total combinations: {sweep.n_jobs}")  # 6
script = sweep.generate_script()               # preview
sweep_id = sweep.submit(dry_run=True)          # or submit()
```

The generated script uses a `NEUROLAB_ARRAY_TASK_ID`-indexed `EXPERIMENTS` array. On a SLURM cluster it is an array batch script; on a machine without SLURM the same body runs as a local array job, with the sweep's `max_concurrent` as its limit. Either way `submit()` returns one id, and task i is `<id>_<i>`:

```bash
#SBATCH --array=0-5%4

EXPERIMENTS=(
    "lora,labram"
    "lora,eegpt"
    "ia3,labram"
    "ia3,eegpt"
    "dora,labram"
    "dora,eegpt"
)

IFS=',' read -r ADAPTER MODEL <<< "${EXPERIMENTS[$NEUROLAB_ARRAY_TASK_ID]}"
python scripts/train.py adapter=$ADAPTER model=$MODEL
```

## Monitoring Jobs

`monitor_jobs` automatically picks the right strategy based on cluster type: `squeue`/`sacct` for SLURM, the local scheduler's state folders otherwise. `cancel_jobs(ids, cluster=...)` cancels on either.

### SLURM Clusters (Expanse, Delta)

```python
from neurolab.jobs import monitor_jobs, wait_for_jobs, JobState

statuses = monitor_jobs(["12345678", "12345679"], cluster="expanse")
for s in statuses:
    print(f"{s.job_id}: {s.state.value} ({s.elapsed})")
```

### Clusters Without SLURM (jamming, amusing)

The same calls work; the states come from the local scheduler.

```python
job_id = job.submit()

statuses = monitor_jobs([job_id], cluster="jamming")
for s in statuses:
    print(f"{s.job_id}: {s.state.value} ({s.elapsed}) {s.reason}")
    # PENDING (reason Dependency / Resources), RUNNING, then COMPLETED or FAILED
    # from the job's exit status
```

### Waiting for Completion

`wait_for_jobs` works for both cluster types:

```python
final = wait_for_jobs(
    [job_id],
    cluster="expanse",  # or "jamming"
    poll_interval=30,
    timeout=7200,  # 2 hour max wait
    on_update=lambda statuses: print(f"Still running: {sum(1 for s in statuses if not s.is_done)}"),
)

for s in final:
    if s.state == JobState.COMPLETED:
        print(f"Job {s.job_id} succeeded")
    elif s.state == JobState.FAILED:
        print(f"Job {s.job_id} failed (exit {s.exit_code})")
```

## Log Retrieval

`get_logs` picks the right log file naming convention per cluster type:

- SLURM: `logs/{name}_{job_id}.out`, `slurm-{job_id}.out`
- Direct: `logs/{name}.out`, `logs/{name}.err`

### SLURM Logs

```python
from neurolab.jobs import get_logs, tail_logs

result = get_logs("12345678", cluster="expanse", log_dir="logs",
                  repo_path="/expanse/projects/nemar/dtyoung/OpenEEG-Bench")

print(result.stdout)           # full stdout
print(result.stderr)           # full stderr
print(result.has_errors)       # True if stderr has content

# Search for errors
for entry in result.errors():
    print(f"[{entry.source}:{entry.line_number}] {entry.line}")

# Search with custom pattern
for entry in result.search(r"epoch \d+.*loss"):
    print(entry.line)

# Quick tail
print(result.tail(n=20))

# One-liner tail
print(tail_logs("12345678", cluster="expanse", n_lines=50))
```

### Logs on Clusters Without SLURM

The same calls work: logs are found by job id. For array task i of job A, pass `"A_i"`.

```python
result = get_logs(job_id, cluster="jamming",
                  log_dir="logs", repo_path="/home/dung/Documents/eb_jepa_eeg")

print(result.tail(n=30))

# Or one-liner
print(tail_logs(job_id, cluster="jamming",
                repo_path="/home/dung/Documents/eb_jepa_eeg", n_lines=50))
```
