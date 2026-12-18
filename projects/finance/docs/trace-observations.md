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
