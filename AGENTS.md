# Working with neurolab

neurolab submits and tracks experiment jobs on the lab's machines over SSH. SLURM clusters (Expanse, Delta) go through sbatch and sacct. Workstations without SLURM (jamming, amusing) go through neurolab's local scheduler. Both give the same job ids, states, logs, dependencies and arrays.

Read [docs/job-submission-guide.md](docs/job-submission-guide.md) before using or changing the job interface. For projects that use neurolab, [skills/neurolab/SKILL.md](skills/neurolab/SKILL.md) is the short version. Install it with `ln -s "$PWD/skills/neurolab" ~/.claude/skills/neurolab`.

## Rules for projects that use neurolab

- **Choose the cluster with `target_cluster()`.** Don't hard-code it or add a project-specific switch. Users switch with `neurolab-target NAME` or `$NEUROLAB_TARGET`. Keep `.neurolab-target` out of git.
- **Machine facts belong in a cluster profile.** Hostnames, accounts, partitions, scratch paths and memory settings go in `neurolab/jobs/profiles/<name>.yaml`, or in a profile registered with `register_cluster_profile()`. Paths that are only about the project, such as checkouts, data roots and venvs, stay in the project's config.
- **Inside a job, read `NEUROLAB_JOB_ID` and `NEUROLAB_ARRAY_TASK_ID`.** Never read `SLURM_*`, which the local scheduler deliberately does not set.
- **Chain jobs with `dependency="afterok:ID"`.** Run grids as arrays (`array_spec` or `SweepConfig`). Both work on every cluster.
- **Always pass `cluster=` (or `--cluster`).** Status, logs and cancel default to `expanse` when you leave it out. Job ids only mean something on the cluster that issued them, so record the cluster next to each id you store.
- **Preview with `job.submit(dry_run=True)`** before the first real submission to a cluster.
- **2FA clusters need an open SSH session.** Expanse and Delta use a ControlMaster socket the user opens with `ssh delta`. If `ssh -O check delta` fails, ask the user to log in. Don't retry in a loop.

## Rules for changing neurolab

- **Run `pytest tests/` before committing.** Tests must not need SSH.
- **Behaviour must stay the same on SLURM and the local scheduler.** A feature that exists only in one mode needs a stated reason in the guide's "One interface for both modes" section.
- **Update the docs with each change.** A new CLI command or public name in `neurolab.jobs.__all__` goes in the guide, `README.md` and `skills/neurolab/SKILL.md`. `tests/test_docs.py` checks this.
- **Keep secrets out of the repo.** Keep account names in profiles. Never put tokens or passwords in the repo.
