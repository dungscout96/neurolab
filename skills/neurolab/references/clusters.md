# Clusters: SSH, profiles, environments

Read this when setting up SSH, adding or changing a cluster profile, or debugging a job's environment (env vars, venv activation).

## Architecture Overview

`neurolab.jobs` uses an SSH-first design. Every remote operation — submitting jobs, checking status, fetching logs — goes through SSH. For 2FA-protected HPC clusters, this relies on SSH ControlMaster connections that you authenticate once and reuse for hours. For clusters without 2FA (like a personal dev machine), it connects directly via IP.

The flow when you call `job.submit()`:

1. Look up the cluster profile (YAML) to get SLURM defaults, modules, paths, env vars
2. Build a shell preamble: `cd` into repo, `git checkout`, load modules, activate venv, export env vars
3. Render a complete script (SLURM batch script or backgrounded shell script)
4. Pipe the script to `ssh <target> sbatch` (SLURM) or `ssh <target> bash -ls` (direct)
5. Parse and return the job ID (from SLURM, or from neurolab's local scheduler)

No files are copied to the remote system. Scripts are piped through stdin. Both return immediately. SLURM queues the job, and on clusters without SLURM the job goes to neurolab's local scheduler (see "What Happens on the Cluster" in [jobs.md](jobs.md)).

## SSH Setup

### HPC Clusters (2FA Required)

For clusters with two-factor authentication (Expanse, Delta), set up SSH ControlMaster in `~/.ssh/config`. This creates a persistent, authenticated connection that avoids repeated 2FA prompts:

```
Host expanse
    HostName login.expanse.sdsc.edu
    User dtyoung
    ControlMaster auto
    ControlPath ~/.ssh/sockets/%r@%h-%p
    ControlPersist 12h

Host delta
    HostName login.delta.ncsa.illinois.edu
    User dtyoung
    ControlMaster auto
    ControlPath ~/.ssh/sockets/%r@%h-%p
    ControlPersist 12h
```

Create the socket directory and authenticate once:

```bash
mkdir -p ~/.ssh/sockets
ssh expanse   # authenticate once with 2FA
# Now all neurolab commands reuse this connection
```

The cluster profile's `ssh_alias` field maps to the `Host` entry name (e.g. `ssh_alias: expanse`).

### Direct SSH (No 2FA)

For clusters without 2FA (like a personal dev GPU), no ControlMaster is needed. The profile uses `login_host` with the IP directly and leaves `ssh_alias` empty:

```yaml
# jamming profile
login_host: 100.113.196.11
ssh_alias: ""  # connects via IP directly
```

The `ssh_target` property resolves to `ssh_alias` if set, otherwise falls back to `login_host`.

## Cluster Profiles

Each cluster has a YAML profile defining its paths, SLURM defaults, modules, and environment. Built-in profiles live in `neurolab/jobs/profiles/`.

### Built-in Clusters

**expanse** — SDSC Expanse HPC with SLURM, gpu-shared partition, CUDA 12.2 modules, conda envs at `/expanse/projects/nemar/dtyoung/conda_envs/`. Connects via `ssh expanse` (ControlMaster alias, 2FA).

**delta** — NCSA Delta HPC with SLURM, gpuA100x4 partition, anaconda3_gpu module. Connects via `ssh delta` (ControlMaster alias, 2FA).

**jamming** — Personal dev GPU workstation at `100.113.196.11`. No SLURM — jobs run directly via SSH. System CUDA, no module loading. Connects via IP directly (no 2FA).

**amusing** — UCSD GPU workstation (RTX 4090) at `amusing.ucsd.edu`, not publicly reachable. No SLURM — jobs run directly via SSH. Storage under `/mnt/win2/dtyoung`. Connects via `ssh amusing`, an alias whose `ProxyJump dung@jamming.ucsd.edu` hops through jamming (see the header of `profiles/amusing.yaml`).

**local** — Fallback for local development. No SSH, no SLURM.

### Listing and Inspecting Clusters

```python
from neurolab.jobs import list_clusters, get_cluster

print(list_clusters())  # ['amusing', 'delta', 'expanse', 'jamming', 'local']

expanse = get_cluster("expanse")
print(expanse.slurm.partition)   # "gpu-shared"
print(expanse.slurm.account)     # "ddp483"
print(expanse.ssh_target)        # "expanse" (alias)
print(expanse.modules)           # ["gpu", "cuda12.2/toolkit/12.2.2"]

jamming = get_cluster("jamming")
print(jamming.ssh_target)        # "100.113.196.11" (IP fallback)
print(jamming.is_hpc)            # False
```

### Auto-Detection

`auto_detect_cluster()` checks (in order): the `NEUROLAB_CLUSTER` env var, hostname substring matching, then falls back to `local`.

```python
from neurolab.jobs import auto_detect_cluster

cluster = auto_detect_cluster()
# On Expanse login nodes → returns expanse config
# On your laptop → returns local config
# With NEUROLAB_CLUSTER=expanse → returns expanse config
```

### Custom Profiles

Register a custom cluster from a YAML file:

```python
from neurolab.jobs import register_cluster_profile

cfg = register_cluster_profile("./my_cluster.yaml")
```

YAML format:

```yaml
name: my_cluster
hostname_patterns: [myhost]
scheduler: slurm        # or "local" for non-SLURM
login_host: 10.0.0.1   # IP or hostname for direct SSH
ssh_alias: my_cluster   # ~/.ssh/config Host entry (leave empty to use login_host)
paths:
  data: /data/root
  scratch: /scratch
  results: /results
  conda_envs: /conda
  cache: /cache
slurm:
  partition: gpu
  account: my-account
  time_limit: "04:00:00"
modules: [cuda/12.0]
conda_env: /path/to/conda/env
env_vars:
  MY_VAR: value
```

## Environment Variables

Environment variables come from two sources, merged at submission time:

1. **Cluster profile defaults** — defined in the YAML profile (e.g. `HF_HOME`, `WANDB_MODE`)
2. **Job-specific overrides** — defined in `Job.env_vars`

Job overrides win when there are conflicts:

```python
# Expanse profile sets WANDB_MODE="offline" by default
job = Job(
    name="train",
    cluster="expanse",
    repo_path="/expanse/projects/nemar/dtyoung/MyProject",
    command="python train.py",
    env_vars={
        "WANDB_MODE": "online",       # overrides cluster default "offline"
        "CUSTOM_SEED": "42",           # job-specific addition
    },
)
```

The generated script will contain:

```bash
export CUSTOM_SEED="42"
export HF_HOME="/expanse/projects/nemar/dtyoung/huggingface_cache"
export MNE_DATA="/expanse/projects/nemar/dtyoung/mne_data"
export WANDB_MODE="online"         # job override won
```

## Virtual Environment Handling

The virtual environment is resolved with this priority:

1. **`job.venv`** — if set, activates this specific environment
2. **Cluster profile `conda_env`** — if `job.venv` is empty, uses the cluster default
3. **`"__none__"`** — set `job.venv = "__none__"` to explicitly skip activation (useful when the command manages its own environment, e.g. `uv run`)

```python
# Uses cluster default conda env
job1 = Job(name="t", cluster="expanse", repo_path="/repo", command="python train.py")

# Uses a specific env for this job
job2 = Job(name="t", cluster="expanse", repo_path="/repo", command="python train.py",
           venv="/expanse/projects/nemar/dtyoung/conda_envs/adapter-finetuning")

# Skips activation entirely (e.g. using uv run which manages its own env)
job3 = Job(name="t", cluster="jamming", repo_path="/repo",
           command="uv run experiments/main.py", venv="__none__")
```
