# AGENTS.md

Unified root instructions for AI coding assistants (Cursor, Claude Code, Codex, and similar) and for the AI review
workflow.

`CLAUDE.md` is a symlink to this file, so every tool reads one source of truth. Skills live under `.agents/skills/`;
`.claude/skills/` and `.codex/skills/` link to them.

Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quality bar

- Prefer focused changes. Do not make unrelated "drive-by" edits; open a separate issue or PR for them.
- You (the human author) own every line submitted. Treat model output as untrusted until reviewed.
- Before opening a PR, run the local checks that mirror CI: `uv run pre-commit run --all-files`, both test lanes
  (see [Common commands](#common-commands)), and DCO sign-off (`git commit -s`). Docs-only changes need only
  pre-commit.
- When a change alters what a workflow plans or submits, show the effect: `nvflow plan` output before and after, or a
  run on a real target. Green unit tests alone are not enough.
- AI-generated tests must assert real behavior; avoid vacuous pass-through tests.
- Update the documentation in the same PR when behavior changes.
- Discuss a significant change in an RFC issue before opening a PR ([docs/rfcs/README.md](docs/rfcs/README.md)).
- Follow [Terminology](#terminology) in code, docs, and PR text.

## Public repository

Everything in this repository is public, including pull requests, issues, and CI logs.

- Never commit credentials, tokens, or key files. Reference secrets through `${oc.env:NAME}` interpolation; NVFlow
  redacts resolved values in plans and diagnostics.
- Do not add internal hostnames or Git hosts, internal registry paths, real cluster names, accounts, partitions or
  user paths, or unreleased model names. Use placeholders. `cluster_configs/` holds templates only; operators keep
  their real targets outside the repository.
- Do not put internal links, chat threads, or internal ticket IDs in code, docs, commit messages, or PR text.

## Terminology

One concept gets one name everywhere: identifiers, config keys, CLI flags, docs, log and error messages, and PR text.
[Core concepts](docs/getting-started/concepts.md) is the source of truth.

- **Project**: a self-contained application bundle with a `project.yaml`. **Recipe**: an optional project-scoped DAG
  of workflows. **Workflow**: a runnable YAML definition that selects, orders, and configures stages. **Stage**: a
  reusable Python unit of work, owned by a project or shared by NVFlow under `nvflow/stages/`. **Task**: a
  scheduler-level command or service that a stage contributes.
- "Step" is only an informal label. The execution unit is a stage selected through `pipeline_stages`.
- A **target** is an operator cluster configuration, selected with `--cluster`. An **engine** is `slurm` (direct
  Slurm) or `ray` (operator-supplied Ray Jobs clusters).

## Code provenance

- Avoid copying code from other repositories; write an independent implementation where possible.
- When copying or adapting external code is necessary, record the source URL, exact revision, and license in the PR
  description and in the header of every file that contains it. Keep all required notices.
- A new or updated third-party dependency needs an Apache-2.0-compatible license and an entry in
  [`LICENSES/THIRD_PARTY_SW_LICENSE_INFO.md`](LICENSES/THIRD_PARTY_SW_LICENSE_INFO.md).

## Pull requests

- Title: Conventional Commit style, `type(optional-scope): imperative summary`. Types are `feat`, `fix`, `docs`,
  `test`, `refactor`, `perf`, `build`, `ci`, `chore`, and `revert`. The optional scope names the area, such as `cli`,
  `core`, `execution`, `ray`, `slurm`, `stages`, or a project name. The PR title check flags titles that don't match.
- Body: fill in [the PR template](.github/PULL_REQUEST_TEMPLATE.md). Explain what changed and why, link the issue or
  say why there is none, list the exact validation run against the final diff, and call out compatibility impact.
- Every commit needs a DCO sign-off (`git commit -s`). PRs are squash-merged, so the PR title becomes the commit
  title on `main`.
- Keep incomplete work as a draft. Mark it ready for review only after reviewing the final diff yourself.
- The AI review workflow (`.github/workflows/ai-review.yml`) reviews a PR from a branch of this repository when it
  is opened or marked ready for review, using the [`pr-review`](.agents/skills/pr-review/SKILL.md) rubric. Anyone with
  write access can comment `/review` to have the new commits reviewed against the earlier findings, or `/review full`
  to start over. An "eyes" reaction on the comment means the review started; if it can't run, the workflow replies
  with why. Drafts and PRs from forks are not reviewed. The review only comments; address each finding, or reply
  with why it does not apply. Run the same rubric locally before marking a PR ready.

## What NVFlow is

NVFlow is the workflow orchestration platform for NeMo-based data generation, training, and evaluation. It loads,
validates, plans, packages, and runs the workflows of independently owned projects, through its direct Slurm engine
or on operator-supplied Ray Jobs clusters. See [Platform architecture](docs/platform/architecture.md).

## Architecture

```text
nvflow/
├── cli/           # User-facing commands and rendering
├── core/          # Target-independent workflow and stage kernel
├── execution/     # Generic planning, running, and submission; engines/ holds slurm.py and ray.py
├── integrations/  # NeMo and other external framework integrations
├── project/       # Project manifests, resolution, loading, and packaging
├── recipe/        # Recipe DAG definition, resolution, and graph planning
├── stages/        # Shared stage implementations
└── utils/         # Narrow, dependency-light worker utilities
projects/          # Maintained projects and the copyable starter (projects/starter/)
cluster_configs/   # Target templates and containers.yaml
dockerfiles/       # Worker and client images, built by docker-bake.hcl and scripts/build_images.sh
```

Rules that tests and reviewers enforce:

- The platform stays independent of concrete projects. Platform code and the wheel never import or depend on a
  project package, and shared packages encode no project policy. `tests/test_architecture_boundaries.py` checks the
  package boundaries.
- Project and recipe contract layers do not import integrations. Execution does not import shared stage
  implementations, and concrete integrations appear only at composition points.
- The engines are isolated. `nvflow/execution/engines/slurm.py` and `nvflow/execution/engines/ray.py` (with
  `nvflow/integrations/ray_jobs/`) never import or fall back to each other. Stages contain no backend detection; they
  may read `PlanningContext.engine` and `target_gpus_per_node` to shape resource requests.
- Every runnable stage provides the exact execution contract: `BaseStage.execution()`, or a subclass of
  `PlannedExecutionStage` or `CapturedExecutionStage` from `nvflow.execution`. Opaque imperative stages are not
  supported.
- Projects never operate the target filesystem directly; they declare expected paths with `ArtifactDeclaration`.
- CLI planning and execution always require `--cluster`. The target is never inferred from workflow YAML.
- Training and data stage workers must import without launcher dependencies; the boundary tests check this.
- A project's launcher dependencies stay in that project's environment, never in the root checkout or other projects.

### Compatibility surfaces

Projects build on these contracts, so changing one is a compatibility change: call it out in the PR and update the
docs. They are workflow YAML and CLI behavior; `load_workflow` and `WorkflowDefinition`; the project manifest,
context, and resolver; the recipe DAG definition, resolver, and graph plan; `BaseStage.execution`, `StageExecution`,
`ExecutionGraph`, and workflow-local stage resolution; the curated `nvflow.integrations.nemo_gym`, `nemo_rl`, and
`nemo_skills` project contracts; the stage command API in `nvflow.execution.commands`; shared `uses` bindings and
project-local class coordinates; and
`nvflow.stages.sdg.document_grounded`. Capture internals, integration script builders, worker entrypoints, and
project-owned utilities are not stable cross-project APIs.

### CLI output and secrets

- Data goes to stdout and messages to stderr, through `write_stdout` and `write_stderr` in `nvflow/cli/output.py`.
  `nvflow run` keeps stdout empty.
- Resolved secret values never reach output. Plans and diagnostics pass through
  `WorkflowDefinition.redact_runtime_values()`, which substitutes `<redacted:...>` placeholders.

## Common commands

```bash
# Contributor setup; also installs the commit-msg hook that checks DCO sign-off
uv sync --all-extras --group ci
uv run pre-commit install

# Lint, format, license headers, internal references, and mypy
uv run pre-commit run --all-files

# The two CI test lanes. The minimal lane needs no NeMo-Skills, NeMo-Run, or Torch and leaves only its CI
# dependencies installed, so rerun the contributor setup after it.
scripts/run_ci_test_lane.sh nemo
scripts/run_ci_test_lane.sh minimal

# Focused tests
uv run pytest tests/test_core.py
uv run pytest -m "not requires_nemo and not requires_nemo_skills"

# Inspect a workflow's launch plan without submitting. Finance and HopChain workflows plan in
# their project's environment: uv run --project projects/<name> nvflow plan ...
uv run nvflow plan --workflow starter:generate --cluster <cluster-config>
```

## Where code and tests go

- Platform code goes in the `nvflow/` package that owns the job (see [Architecture](#architecture)). A project's code,
  prompts, configs, docs, and tests stay inside `projects/<name>/`.
- Platform contract and cross-project tests live in `tests/`; project behavior is tested in `projects/<name>/tests/`.
- Tests that need NeMo-Run, or compare against NeMo-Skills, use `@pytest.mark.requires_nemo`. Tests that plan or run
  work still needing NeMo-Skills, such as its deprecated generation API, also use `@pytest.mark.requires_nemo_skills`.
  Markers are strict: register a new one in `pyproject.toml` before using it.
- Stable command and config snapshots live in `tests/fixtures/`.

## Code style

- `pyproject.toml` is authoritative for Python, Ruff, mypy, and pytest settings; `.pre-commit-config.yaml` is
  authoritative for the hooks that enforce them.
- Python `>=3.13.14,<3.14`. Ruff lints and formats, with a line length of 100.
- Prefer the smallest clear implementation that meets current requirements. Do not add abstractions, options, or
  layers for hypothetical needs.
- Annotate new or changed public functions, using current typing forms such as `X | None` and `list[int]`.
- mypy runs in pre-commit with relaxed settings; it is not a strict type gate.
- Raise specific exceptions with actionable context. Catch broadly only at a deliberate boundary where the error is
  reported or translated.
- Every new Python file starts with the NVIDIA Apache-2.0 header that the `check-license-headers` hook enforces. Copy
  it from an existing file; the year may differ.

## Pre-commit hooks

Notable hooks are `check-license-headers`, `check-internal-references` (only public `nvidia.com` hosts; extend its
allowlist when you add a link to another public one), `ruff`, `ruff-format`, and `mypy`. `check-dco` runs on each commit message. Hooks that modify files make the first run fail;
stage the changes and run again.

## Dependencies

- Runtime and CI tooling dependencies share one `uv.lock`. Prefer a narrow update with
  `uv lock --upgrade-package <package>`, then `uv lock --check`, and commit `pyproject.toml` and `uv.lock` together.
- Each project in `projects/` has its own `uv.lock`, for this checkout's NVFlow; relock them with
  `uv lock --project projects/<name>` when NVFlow's dependencies, extras or dependency groups change. uv applies overrides and constraints only from
  the project it installs, so each project repeats NVFlow's; tests check that they match.
- NeMo-Skills is not an NVFlow dependency. The projects whose workflows still need it declare it, with the overrides it
  needs, until those workflows move to NeMo Gym.
- An update must add no fixable HIGH or CRITICAL vulnerabilities. CI does not scan PRs, only `main` weekly and each
  release, so run the scan yourself:
  `trivy fs --scanners vuln --include-dev-deps --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 .`

## Skills

Vetted skills live under `.agents/skills/`:

- [`pr-review`](.agents/skills/pr-review/SKILL.md): the review rubric that the AI review workflow applies to every PR,
  and that authors run locally for a self-review.
