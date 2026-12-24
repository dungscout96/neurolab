# neurolab

Run experiment jobs on any of the lab's machines through one interface:
- HPC clusters with SLURM (Expanse, Delta);
- GPU workstations without SLURM (jamming, amusing), through neurolab's own local scheduler.

You write a `Job`, and neurolab pipes a script over SSH. You get back a job id that works the same way everywhere: status, cancel, logs, dependencies and arrays.

```python
from neurolab.jobs import Job, target_cluster, wait_for_jobs, get_logs

cluster = target_cluster(default="delta", choices=["delta", "amusing"]).name
job = Job(name="train", cluster=cluster, repo_path="/path/on/that/cluster/repo",
          command="python train.py", branch="")
job_id = job.submit()                        # job.submit(dry_run=True) prints the script
print(wait_for_jobs([job_id], cluster=cluster)[0].state)
print(get_logs(job_id, cluster=cluster, repo_path=job.repo_path).tail(20))
```

## Install

```bash
uv add "neurolab @ git+https://github.com/dungscout96/neurolab"   # in a project
pip install -e ".[dev]"                                             # working on neurolab itself
```

## Command line

| Command | Does |
|---|---|
| `neurolab-submit --name N --cluster C --repo DIR --command CMD [--after afterok:ID] [--array 0-9%2] [--dry-run]` | submit a job |
| `neurolab-status ID... --cluster C` | job states (`<id>_<i>` for an array task) |
| `neurolab-logs ID --cluster C --repo DIR [--tail N] [--errors]` | read a job's log |
| `neurolab-cancel ID... --cluster C` | cancel jobs |
| `neurolab-target [NAME] [--default] [--scope DIR]` | show or set where a project's jobs go |

## Documentation

- [docs/job-submission-guide.md](docs/job-submission-guide.md): the full guide. It covers SSH setup, cluster profiles, choosing the target cluster, `Job` fields, the local scheduler, sweeps, monitoring and logs.
- [AGENTS.md](AGENTS.md): rules for coding agents using or changing neurolab.
- [skills/neurolab/SKILL.md](skills/neurolab/SKILL.md): a Claude Code skill for projects that use neurolab.
- Cluster profiles: [neurolab/jobs/profiles/](neurolab/jobs/profiles/).
