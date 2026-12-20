# Inspect finance agent observations

The optional [Bake targets](../configs/docker-bake.trace.hcl) select the finance agent
[observability revision of NeMo Gym](https://github.com/NVIDIA-NeMo/Gym/blob/9428d9e5e5494bd632866f165e858eb06c01b0e2/responses_api_agents/finance_agent/app.py#L373).
Use them to collect a separate evaluation sample with per-rollout tool and token
statistics. Existing runs can be inspected directly.

## Check the producer

From a clean NVFlow checkout on the build host, load the project configuration
alongside the root Bake file. The first command only inspects the build plan.

```bash
BUILDX_BAKE_FILE=docker-bake.hcl:projects/finance/configs/docker-bake.trace.hcl \
  REGISTRY=example.invalid/dev docker buildx bake finance-trace-gym --print
```

The base context, upstream `GYM_GIT_REF`, and both `NEMO_GYM_COMMIT` arguments
should all select `9428d9e5e5494bd632866f165e858eb06c01b0e2`. The worker tag
ends in `nvflow-finance-trace-gym:9428d9e`. The standard `nemo-gym` and
`nemo-rl` targets keep their own revisions.

For a new sample, follow the [worker image guide](../../../dockerfiles/docker_instructions.md#1-build)
to set `REGISTRY` and prepare the builder. This command **builds and pushes**
only the opt-in worker through NVFlow's standard multi-architecture script.
The script calls Bake for both tag discovery and the build, so both need the
project file. Scope the setting to this invocation.

```bash
BUILDX_BAKE_FILE=docker-bake.hcl:projects/finance/configs/docker-bake.trace.hcl \
  scripts/build_images.sh finance-trace-gym
```

## Plan an isolated evaluation

Use a separate operator target and a fresh workspace for the existing
`shared-gym-smoke` workflow. Preserve the default training targets. Record
the image digest and source revision with the run.

- **Slurm** — stage the worker as a SquashFS image and set `containers.nemo-gym`
  to its path in the new target. Mount fresh storage at `/workspace`.
- **Ray** — point `ray.routes.nemo-gym` to an independently provisioned cluster
  running the trace worker. Set its `expected_image` to the deployed identity.
  All participating clusters must see the same isolated workspace.

Check that no mount shadows `/opt/nemo-gym`. Changing the image alone can
leave earlier prepared data and completed jobs eligible for reuse.

```bash
uv run nvflow plan --workflow finance:eval/shared-gym-smoke \
  --cluster trace_eval -e fabv11 --verbose
```

Replace `trace_eval` with the target name. The plan submits no jobs.
The shared `eval_data` stage prepares both SecQUE and FAB v1.1. The filter
limits model evaluation to `fabv11`, which uses `finance_agent` with
`finance_sec_search`. The hosted judge and live tools require the same
environment as the [standard evaluation](workflows/05-eval.md).
The SecQUE-only smoke workflow uses another agent. This Gym revision lacks
`truncate_on_window_cut`. Keep these results separate from FrontierFinance
runs that rely on that behavior.

## Inspect a completed run

Set `BUNDLE` to the completed analysis job directory. For the example above,
its path relative to the workspace is
`outputs/finance/shared-gym-suite-smoke/qwen3-4b/collect-rollouts/fabv11/jobs/job-1-analyze-rollouts`.
This checks the metrics file against the completion record before printing
aggregate observations. It does not validate the full rollout bundle.

```bash
python - "${BUNDLE:?set BUNDLE to the completed analysis job}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

job = Path(sys.argv[1])
marker = json.loads((job / "completion.json").read_bytes())
data = (job / "analysis/nvflow_metrics.json").read_bytes()
expected = (marker.get("artifacts_sha256") or {}).get("nvflow_metrics")
if hashlib.sha256(data).hexdigest() != expected:
    sys.exit("Missing or stale metrics completion evidence")
entries = json.loads(data)["entries"]
if not entries:
    sys.exit("No metrics entries in this bundle")
for index, entry in enumerate(entries):
    metrics = entry.get("agent_metrics") or {}
    observations = {k: v for k, v in metrics.items()
                    if any(part == "obs" or part.startswith("obs_") for part in k.split("/"))}
    print(index, json.dumps(observations, sort_keys=True) if observations else "unavailable")
PY
```

Gym records observations on each verified row in `outputs/rollouts.jsonl`.
Its aggregate separates official `key_metrics` from diagnostic
`agent_metrics`. The [NVFlow metrics worker](../../../nvflow/integrations/nemo_gym/workers/nvflow_metrics.py)
preserves both. Read the JSON for the full set of diagnostics. The existing
[comparison CSV](../scripts/eval_metrics.py) selects only a subset of the metrics.

| Question | Fields and interpretation |
| --- | --- |
| How much did the model generate? | Use `obs_agent_output_tokens`. Reasoning tokens are a subset. Keep agent inputs and the retrieval model's usage separate. |
| Was usage observed? | Report `obs/agent_reasoning_tokens_coverage` and `obs/retrieval_reasoning_tokens_coverage` next to their means. Preserve missing values. For older rows check whether the producer captured retrieval usage. |
| Were there repeated calls? | `obs_tool_calls_by_name` counts attempts. Match calls to results by `call_id` in `response.output` before comparing arguments, outputs and intervening progress. |
| Did errors affect the run? | Separate model errors from external failures and budget limits. Inspect `obs_positive_reward_with_model_tool_error` alongside the benchmark's actual pass criterion. Positive reward can include partial credit. |

Keep derived observations in a separate output directory so that rereading the
same evidence leaves the original bundle and its completion record intact.

## Analyze a run or compare two runs

The [trace analysis workflow](../workflows/eval/trace-analysis.yaml) plans one CPU
task. It reads completed collections and leaves collection, scoring and training
unchanged. The launcher needs no analysis libraries. Select an isolated target
whose `nemo-skills` worker Python has a trusted analyzer installed as described
below. The stock worker does not ship that plugin. Static planning does not
check the target filesystem or installed packages.

The default container is `nemo-skills`. For example, a Slurm task can use
`installation_command: 'export PATH="/opt/analysis/bin:$PATH"'` to select a
prepared worker environment before starting Python. NVFlow runs this setup
under `set -e`. On Ray, provision dependencies in the worker image. Ray
rejects runtime package installation.

Set `collections.baseline` to the absolute collection root **above** `jobs/`.
The default points to the FAB v1.1 smoke example. To compare runs, add
`candidate` and choose a fresh writable directory outside both collections.
For example, edit these fields under `stages.analyze_traces` in a workflow copy.

```yaml
collections:
  baseline: /workspace/outputs/baseline/collect-rollouts/fabv11
  candidate: /workspace/outputs/candidate/collect-rollouts/fabv11
output_dir: /workspace/outputs/finance/trace-analysis/run-01
analyzer: pinned
checks:
  repeated_tool: {min_calls: 2}
```

Plan the bundled workflow first. Replace the target name with your isolated
analysis target. The second command submits the task.

```bash
uv run nvflow plan --workflow finance:eval/trace-analysis --cluster trace_eval --verbose
uv run nvflow run --workflow finance:eval/trace-analysis --cluster trace_eval --all
```

The worker checks the native analyzed completion record, materialized inputs,
rollouts and all declared artifacts including `nvflow_metrics`. It skips rows
with a top-level `mask_sample` flag or a nested flag in an `instance_config`
object. Other types of `instance_config` carry no nested mask. The worker
checks the sources again before publication. Whole counts written
as `3.0` are accepted. Fractional counts, negative values and booleans are invalid.

Repeating an identical run verifies the three output hashes in `completion.json`
and reuses the report without calling the analyzer again. The input completion
records, analyzer name, revision, protocol and check options must match. Choose
a fresh `output_dir` for changed inputs, a different configuration or a fresh
judge pass. A mismatched or damaged completed report is never overwritten.

The worker claims the directory by atomically creating `.analysis-in-progress/`
on the shared filesystem. Concurrent writers fail immediately. When the CLI
worker receives `SIGTERM`, it attempts to release its claim and exits with
status 143. A `SIGKILL`, a lost node or a signal that never reaches the
worker can leave the claim behind. After verifying the previous job is no longer
running, remove the empty claim directory with `rmdir` or select a new output
path. Only consume results whose hashes match `completion.json`.

- Open `report.html` for totals, coverage and up to ten examples per collection.
- Use `assessments.jsonl` for every unmasked row, its one-based line in
  `outputs/rollouts.jsonl`, event IDs, observations and pair key.
- Use `summary.json` for source and check fingerprints, analyzer revision,
  verdict counts and comparisons. A pair requires identical Gym task and rollout
  indices and identical visible request fields. Reordered records can match,
  changed instructions cannot. Use the same benchmark and sampling conventions.
  New and resolved hits only count pairs with two definite verdicts. Mean changes
  use candidate minus baseline where both metrics exist. Missing values stay null.

### Add a capability review

Set `ai_summary: zh` (Simplified Chinese) or `ai_summary: en` (English)
under `stages.analyze_traces` alongside `checks`. Omit it for the default
offline report. This adds one synthesis request to the same task for a single
run or a comparison. It works independently of any per-attempt judge.

Configure `TRACE_JUDGE_URL` (an approved OpenAI-compatible HTTPS base URL
such as `https://judge.example.invalid/v1`), `TRACE_JUDGE_MODEL` (a pinned
model version) and `TRACE_JUDGE_KEY` in the worker environment. HTTP is
limited to loopback tests. The endpoint must accept `/chat/completions`
requests with JSON object mode. Keep credentials out of workflow files.

The synthesis request contains check names and optional static analyzer
labels, coverage, counts, known tool categories and aggregate metrics over
**all unmasked attempts**. It excludes requests, arguments, results, grading
data, event IDs, line numbers and individual explanations. A separate
per-attempt judge may need trace content. Review its data policy independently.

- Check repeated calls alongside the other selected checks. The report
  compares their prevalence with and without repeats on definite verdicts.
  Cited tool categories can overlap. Unresolved citations remain unattributed.
- On matched attempts, compare changes in mean tool calls for new, resolved,
  persistent and absent hits. Missing counts stay outside each denominator.
  Where recorded, the report splits model errors into invalid tool names,
  invalid arguments and usage errors.
- Read the overview and prioritized hypotheses at the top of `report.html`.
  Each includes an alternative explanation and a proposed test. Expand its
  evidence to see locally computed statistics and available sample lines.
  `summary.json` stores the review and evidence under `ai_summary`. The
  worker validates structure and citation keys. Reviewers still need to
  verify the interpretation and any relationship to task success.

Missing settings fail configuration. No definite verdicts or an oversized
aggregate input skips inference. A failed request or invalid response leaves
the numeric report available with an explicit status. Completed reports
include these outcomes. Use a fresh output directory to retry. Reuse checks
the language, synthesis version and a digest of endpoint, model and prompt.

### Worker analyzer contract

Use a separate, versioned worker image on the analysis target. Register exactly
one Python entry point in group `nvfinance.trace_analyzers` under the configured
name. Pin the implementation, its dependencies and the image digest. The factory
receives the selected check names and option mappings and should reject unknown
options. Its instance exposes `protocol = 1`, a nonempty `revision` string
and `analyze(record)`. The example expects a `pinned` analyzer supporting a
`repeated_tool` check for identical calls and results across decision turns.
A repeat can be intentional. Inspect the linked events before drawing conclusions.

The record contains only the request's `input`, `instructions`, `tools` and
`tool_choice` fields when present, under `responses_create_params`, plus
`response.output`. This still includes potentially sensitive evidence. Keep it
local unless explicitly authorized to use a judge. Configure credentials on
the worker and keep them out of workflow options.

Return one entry per selected check with a `verdict` and a list of string
`event_ids`. Use `observed` with at least one cited event, `not_observed`
for a definite negative, `insufficient_evidence` for an unresolved question
and `error` for a failed check. An optional `reason` of up to 500 characters
may explain the finding. Return safe identifiers and descriptions only.
The report persists them. Never include raw trace text, service errors or secrets.
