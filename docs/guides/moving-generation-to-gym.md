# Moving generation from NeMo-Skills to NeMo Gym

NVFlow no longer needs NeMo-Skills to plan or submit work. Direct Slurm builds
NeMo-Run executors and experiments itself, and the `execution` extra no longer
installs NeMo-Skills. What still uses NeMo-Skills is deprecated:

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
  under the new one, with a warning.
- Set `NVFLOW_DISABLE_MOUNT_CHECK` as well as `NEMO_SKILLS_DISABLE_MOUNT_CHECK`:
  jobs NVFlow submits read the new name first, while jobs NeMo-Skills still
  submits read only the old one.
- Keep cluster configs where `nvflow` looks for them: `NVFLOW_CONFIG_DIR`, else
  `cluster_configs`. Only code that calls `load_target_config` itself still falls
  back to `NEMO_SKILLS_CONFIG_DIR`.

Jobs still export `NEMO_SKILLS_SANDBOX_PORT` and `NEMO_SKILLS_JOB_UUID`, as they
did when NeMo-Skills submitted them.

## What a recipe sees

Project environments that NVFlow manages keep installing NeMo-Skills until the
API is removed, so projects run unchanged; planning warns once per stage that
uses any of these, naming what to do instead. An environment you install
yourself, such as a checkout's own (`uv sync --extra execution`), a client
image's root environment, or `pip install "nvflow[execution]"`, no longer
includes NeMo-Skills. There:

- planning a stage that uses the API fails before anything is submitted, naming
  the `nemo-skills` extra (`uv sync --extra execution --extra nemo-skills`);
- the code bundle leaves out `nemo_skills`, which it otherwise copies from the
  launcher, so planning a stage whose jobs run it, such as finance SFT data
  preparation, fails the same way;
- a stage that waits on an experiment submitted before this release needs the
  extra even after that experiment finishes: NeMo-Run reads every saved job
  back, and those jobs name NeMo-Skills classes.

A project cannot declare `nvflow[nemo-skills]` in its own dependencies: uv
accepts NeMo-Skills' git pin only from the environment's own project.

Experiments this release submits name NVFlow's own classes, which an older
NVFlow cannot read; upgrade every launcher that shares a NeMo-Run home
(`~/.nemo_run`).

In the maintained projects these stages still need NeMo-Skills: finance
question validation in GRPO workflows, template-based SDG generation, VALS
agentic trajectories and SFT data preparation; HopChain image filtering and SDG;
and the starter's example stage. `nvflow plan` warns about each such stage.

## Moving to NeMo Gym

Generate with `nvflow.integrations.nemo_gym.generation`. A stage's `execution`
calls `plan_gym_generation` with a `rollout` block, as the platform's rubric
generation does in `nvflow/stages/rubric_generation/gym_generation.py`; a
captured stage sets `capture_strategy = "gym_generation"` and calls
`submit_gym_generation` instead. The rollout's `models.policy` replaces
`stage_kwargs` such as `model`, `server_type` and `server_gpus`. See
[Rubric generation](rubric-generation.md) for a complete example. Once your
stages no longer use the deprecated API or `nemo_skills` on workers, drop the
extra.
