# Moving generation from NeMo-Skills to NeMo Gym

NVFlow no longer needs NeMo-Skills to plan or submit work, and no longer installs
it. Direct Slurm builds NeMo-Run executors and experiments itself. What still
uses NeMo-Skills is deprecated:

- NVFlow's NeMo-Skills generation API: `plan_generate`, and the `generate`
  wrapper in `nvflow.integrations.nemo_skills.commands` that captured stages call;
- `run_cmd` options that only NeMo-Skills implements, such as `model`,
  `server_*`, `with_sandbox` and `mount_paths`;
- jobs that run the `nemo_skills` package NVFlow ships with their code.

`run_cmd` and `wrap_arguments` for plain commands stay supported; NVFlow submits
those commands itself.

## Names that go away with NeMo-Skills

NVFlow's own names no longer mention NeMo-Skills. The old ones keep working until
NeMo-Skills is removed:

- Import `run_cmd` and `wrap_arguments` from `nvflow.execution.commands`.
  `nvflow.integrations.nemo_skills.commands` still provides them; its `run_cmd`
  is NeMo-Skills' wrapper, which submits through NeMo-Skills when called outside
  planning.
- Plans name command jobs `command` and multi-group jobs `command_groups`, where
  they said `nemo_skills.run_cmd` and `nemo_skills.pipeline`; `nvflow plan
  --verbose` shows the new names. A task a stage builds with an old name plans
  under the new one, with a warning. Plan and graph digests change with the
  names, so a Ray run in flight across the upgrade is not reattached: let it
  finish, or stop it, before running the workflow again.
- Import `stage_plan_from_jobs` from `nvflow.integrations.nemo_gym.job_groups`,
  `portable_cluster_config` from `nvflow.cluster.config` and
  `dependency_sbatch_kwargs` from `nvflow.integrations.nemo_run.policy`, and use
  `nvflow.cluster.ClusterFilesystem` where code used `NemoSkillsTargetFilesystem`
  or `LauncherFS`. `nvflow.integrations.nemo_skills` and
  `nvflow.integrations.nemo_gym.launcher_fs` still provide them.
- Set `NVFLOW_DISABLE_MOUNT_CHECK` as well as `NEMO_SKILLS_DISABLE_MOUNT_CHECK`:
  jobs NVFlow submits read the new name first, while jobs NeMo-Skills still
  submits read only the old one.
- Keep cluster configs where `nvflow` looks for them: `NVFLOW_CONFIG_DIR`, else
  `cluster_configs`. Only code that calls `load_target_config` itself still falls
  back to `NEMO_SKILLS_CONFIG_DIR`.

Jobs still export `NEMO_SKILLS_SANDBOX_PORT` and `NEMO_SKILLS_JOB_UUID`, as they
did when NeMo-Skills submitted them.

## What a recipe sees

NVFlow no longer installs NeMo-Skills. A project whose stages still need it
declares it in its own `pyproject.toml`, as finance and HopChain do, and runs
`nvflow` in its own environment; from an NVFlow checkout:

```bash
uv run --project projects/<name> nvflow plan --workflow <workflow> --cluster <cluster>
```

Copy the `[tool.uv]` settings of `projects/finance/pyproject.toml` with it: uv
applies overrides and constraints only from the project it installs, so a
project repeats NVFlow's, and NeMo-Skills needs its own, starting with the
NeMo-Run release NVFlow pins in place of NeMo-Skills' NeMo-Run from git.

There, planning warns once per stage that uses any of these, naming what to do
instead. In an environment without NeMo-Skills, such as the checkout's own
(`uv sync`), the client image's root environment, or `pip install nvflow`:

- planning a stage that uses the API fails before anything is submitted, saying
  it needs NeMo-Skills in the project's environment;
- the code bundle leaves out `nemo_skills`, which it otherwise copies from the
  launcher, so planning a stage whose jobs run it, such as finance SFT data
  preparation, fails the same way;
- a stage that waits on an experiment submitted before this release needs
  NeMo-Skills even after that experiment finishes: NeMo-Run reads every saved job
  back, and those jobs name NeMo-Skills classes.

Experiments this release submits name NVFlow's own classes, which an older
NVFlow cannot read; upgrade every launcher that shares a NeMo-Run home
(`~/.nemo_run`).

In the maintained projects these stages still need NeMo-Skills: finance SFT
data preparation, and HopChain image filtering and SDG. `nvflow plan` warns
about each such stage.

## Moving to NeMo Gym

Generate with `nvflow.integrations.nemo_gym.generation`. A stage's `execution`
calls `plan_gym_generation` with a `rollout` block. The smallest example is the
starter's stage, `projects/starter/my_project/stage.py`: it collects one reply
per row on Gym's `format_verification` environment, which NVFlow ships, with a
verifier that accepts any reply. The platform's rubric generation does the same
in `nvflow/stages/rubric_generation/gym_generation.py`, with a verifier that
checks each reply's format. A captured stage sets
`capture_strategy = "gym_generation"` and calls `submit_gym_generation` instead.
The rollout's `models.policy` replaces `stage_kwargs` such as `model`,
`server_type` and `server_gpus`. See [Rubric generation](rubric-generation.md)
for a complete example. Finance's generation steps keep their NeMo-Skills
output files and parse scripts:
`projects/finance/nvfinance/stages/shared/gym_generation.py` plans each step
with the sampling defaults NeMo-Skills sent, and
`projects/finance/nvfinance/utils/shared/gym_replies.py` writes each reply beside
its row. Once your stages no longer use the deprecated API or
`nemo_skills` on workers, drop NeMo-Skills and the settings it needs from your
project's `pyproject.toml`, and keep NVFlow's.

A project copied from the v1.2.0 starter generates through NeMo-Skills, which
NVFlow 1.2.0 provided, so it keeps working only while it stays on v1.2.0. Before
moving it to a later NVFlow, take this starter's stage, the `rollout` block of
its `workflows/generate.yaml` and its `pyproject.toml` settings, point its
`[tool.uv.sources].nvflow` at `main` (or, once it exists, the first release
after v1.2.0), then run `uv lock --upgrade-package nvflow`; its jobs then need
the `nemo-gym` image
instead of `nemo-skills`. To keep generating through NeMo-Skills instead,
declare it with the settings it needs, as `projects/finance/pyproject.toml` does.
