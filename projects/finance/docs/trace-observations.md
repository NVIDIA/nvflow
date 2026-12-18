# Inspect finance agent observations

The optional [Bake targets](../docker-bake.trace.hcl) select the finance agent
[observability revision of NeMo Gym](https://github.com/NVIDIA-NeMo/Gym/blob/9428d9e5e5494bd632866f165e858eb06c01b0e2/responses_api_agents/finance_agent/app.py#L373).
Use them to collect a separate evaluation sample with per-rollout tool and token
statistics. Existing runs can be inspected directly.

## Check the producer

From the NVFlow checkout, inspect the build plan without building or publishing an image.

```bash
REGISTRY=example.invalid/dev docker buildx bake \
  -f docker-bake.hcl -f projects/finance/docker-bake.trace.hcl \
  --print finance-trace-gym
```

The base context, upstream `GYM_GIT_REF`, and both `NEMO_GYM_COMMIT` arguments
should all select `9428d9e5e5494bd632866f165e858eb06c01b0e2`. The worker tag
ends in `nvflow-finance-trace-gym:9428d9e`. The standard `nemo-gym` and
`nemo-rl` targets keep their own revisions.

For a new sample, build only `finance-trace-gym` using the operator's registry
and normal image distribution process. Use a separate target configuration
whose `nemo-gym` container points to that worker and a new output directory.
Record the image digest and source revision alongside the run. Leave shared
training targets unchanged.

Use a benchmark that runs `finance_agent`, such as `finance_sec_search`. The
default SecQUE smoke test uses a different agent. This Gym revision lacks
`truncate_on_window_cut`. Keep these results separate from FrontierFinance
runs that rely on that behavior.

## Inspect a completed run

Set `BUNDLE` to the directory containing `outputs/` and `analysis/`. The
following command prints aggregate observations without exposing the prompts
or tool results.

```bash
python - "$BUNDLE/analysis/nvflow_metrics.json" <<'PY'
import json
import sys
from pathlib import Path

for index, entry in enumerate(json.loads(Path(sys.argv[1]).read_text())["entries"]):
    metrics = entry.get("agent_metrics") or {}
    observations = {k: v for k, v in metrics.items() if k.startswith(("mean/obs_", "obs/"))}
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
