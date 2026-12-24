"""Parameter sweep generation and submission.

Creates array jobs from combinatorial parameter grids, following the
pattern used in OpenEEG-Bench's sweep scripts.

Sweeps are built on top of Job — you provide a base job configuration
and a parameter grid, and the sweep becomes one array job that iterates
over all combinations: a SLURM array on SLURM clusters, a local-scheduler
array elsewhere. Both return one job id; task i is '<id>_<i>' and logs to
'<name>_<id>_<i>.out'.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from neurolab.jobs.config import get_cluster
from dataclasses import replace

from neurolab.jobs.submit import Job, ssh_run, _build_preamble, _SLURM_IDS


@dataclass
class SweepConfig:
    """Configuration for a parameter sweep.

    Generates all combinations from the parameter grid and creates
    a SLURM array job. Built on top of the Job model — inherits
    repo_path, branch, venv, and cluster from a base Job spec.

    Usage:
        sweep = SweepConfig(
            base=Job(
                name="adapter_sweep",
                cluster="expanse",
                repo_path="/expanse/projects/nemar/dtyoung/OpenEEG-Bench",
                venv="/expanse/projects/nemar/dtyoung/conda_envs/adapter-finetuning",
                command="",  # overridden by command_template
            ),
            command_template="python scripts/train.py adapter={adapter} model={model}",
            parameters={"adapter": ["lora", "ia3", "dora"], "model": ["labram", "eegpt"]},
            max_concurrent=4,
        )
        script = sweep.submit(dry_run=True)
    """

    base: Job
    """Base job configuration (cluster, repo_path, branch, venv, etc.)."""

    command_template: str
    """Command with {param_name} placeholders (e.g. 'python train.py adapter={adapter}')."""

    parameters: dict[str, list[str]]
    """Parameter grid: each key maps to a list of values to sweep over."""

    max_concurrent: int = 4
    """Maximum simultaneous array tasks (%N in --array). On a local cluster
    the machine's local.max_concurrent caps it further."""

    @property
    def combinations(self) -> list[dict[str, str]]:
        """Generate all parameter combinations."""
        keys = list(self.parameters.keys())
        values = list(self.parameters.values())
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    @property
    def n_jobs(self) -> int:
        return len(self.combinations)

    def generate_script(self) -> str:
        """Generate a SLURM array job script for this sweep."""
        return generate_sweep_script(self)

    def submit(self, dry_run: bool = False) -> str:
        """Generate and submit the sweep.

        Args:
            dry_run: If True, return the script without submitting.

        Returns:
            The array job id, or the script content if dry_run.
        """
        return submit_sweep(self, dry_run=dry_run)


def _sweep_body(sweep: SweepConfig) -> str:
    """The part of a sweep script that is the same everywhere: the parameter
    grid, picking this task's row by $NEUROLAB_ARRAY_TASK_ID, and the
    parameterized command."""
    combos = sweep.combinations
    n_jobs = len(combos)
    param_keys = list(sweep.parameters.keys())

    experiments_block = "\n".join(
        '    "' + ",".join(combo[k] for k in param_keys) + '"' for combo in combos)
    read_vars = " ".join(k.upper() for k in param_keys)
    ifs_line = f'IFS=\',\' read -r {read_vars} <<< "${{EXPERIMENTS[$NEUROLAB_ARRAY_TASK_ID]}}"'

    command = sweep.command_template
    for key in param_keys:
        command = command.replace(f"{{{key}}}", f"${key.upper()}")
    echo_params = ", ".join(f"{k}=${k.upper()}" for k in param_keys)

    return "\n".join([
        f"# ── Parameter grid ({n_jobs} combinations) ──",
        "EXPERIMENTS=(",
        experiments_block,
        ")",
        "",
        "# Parse parameters for this array task",
        ifs_line,
        "",
        f'echo "=== Sweep task $NEUROLAB_ARRAY_TASK_ID / {n_jobs - 1} ==="',
        f'echo "Parameters: {echo_params}"',
        "",
        command,
    ])


def _array_spec(sweep: SweepConfig) -> str:
    return f"0-{sweep.n_jobs - 1}%{sweep.max_concurrent}"


def generate_sweep_script(sweep: SweepConfig) -> str:
    """Generate the script for a parameter sweep.

    On a SLURM cluster this is an array batch script, following the pattern
    from OpenEEG-Bench's job_sweep.slurm. Elsewhere it is the local
    scheduler's submission script for the same array (see local.py).
    """
    base = sweep.base
    cfg = get_cluster(base.cluster)
    if cfg.slurm is None:
        from neurolab.jobs.local import render_submit

        return render_submit(_local_job(sweep), cfg)

    slurm = cfg.slurm
    time_limit = base.time_limit or slurm.time_limit
    partition = base.partition or slurm.partition
    account = base.account or slurm.account
    cpus = base.cpus_per_task or slurm.cpus_per_task
    mem = base.mem_gb or slurm.mem_gb

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={base.name}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --account={account}",
        f"#SBATCH --nodes={slurm.nodes}",
        f"#SBATCH --ntasks-per-node={slurm.tasks_per_node}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --gpus={base.gpus}",
        f"#SBATCH --mem={mem}G",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --array={_array_spec(sweep)}",
        f"#SBATCH --output={base.log_dir}/{base.name}_%A_%a.out",
        f"#SBATCH --error={base.log_dir}/{base.name}_%A_%a.err",
    ]
    if slurm.qos:
        lines.append(f"#SBATCH --qos={slurm.qos}")
    lines += [
        "",
        _build_preamble(base, cfg),
        _SLURM_IDS,
        "",
        f"mkdir -p {base.log_dir}",
        "",
        _sweep_body(sweep),
    ]
    return "\n".join(lines) + "\n"


def _local_job(sweep: SweepConfig) -> Job:
    """The sweep as one local-scheduler array job."""
    return replace(sweep.base, command=_sweep_body(sweep), array_spec=_array_spec(sweep))


def submit_sweep(sweep: SweepConfig, dry_run: bool = False) -> str:
    """Submit a sweep as one array job via SSH.

    Args:
        sweep: Sweep configuration.
        dry_run: If True, return script without submitting.

    Returns:
        The array job id, or the script content if dry_run.
    """
    script = generate_sweep_script(sweep)
    if dry_run:
        return script

    base = sweep.base
    cfg = get_cluster(base.cluster)
    if cfg.slurm is None:
        return _local_job(sweep).submit()

    # Ensure log dir exists
    ssh_run(cfg, f"mkdir -p {base.repo_path}/{base.log_dir}", check=False)

    # Pipe to sbatch via stdin
    result = ssh_run(cfg, "sbatch", stdin=script)
    output = result.stdout.strip()
    if "Submitted" in output:
        return output.split()[-1]
    return output
