# Compare Gym traces for post-training research

Two models can earn the same score while taking different actions. A learner
can outperform a reference on error recovery and still struggle to respect
a tool budget. Use paired trace reviews to identify a specific behavior,
locate the evidence and design an experiment on new tasks.

## Choose a review

| Research question | Workflow | Judge requests for N eligible sampled pairs |
| --- | --- | --- |
| What unexpected pattern would I miss with a checklist? | [Discovery](../../projects/finance/workflows/eval/trace-discovery.yaml) | 2N + 1 |
| What changed across the whole trajectory? | [Overall comparison](../../projects/finance/workflows/eval/trace-comparison.yaml) | 2N + 1 |
| Does a particular hypothesis survive focused review? | [Three focused reviews and synthesis](../../projects/finance/workflows/eval/trace-study.yaml) | 6N + 1 |

Each analysis stage compares both orderings. The last request is optional
English synthesis and runs only when there is usable evidence. The table
assumes every sampled pair fits the input limit. For K independent stages
on the same N pairs, budget up to 2KN + 1 logical requests. The pinned
Gym judge may retry each ordering up to three total attempts on transient
errors, for up to 6KN + 1 HTTP attempts including synthesis. The overall rubric
covers all six aspects in each ordering. Each focused stage reads the
original trajectories without seeing earlier verdicts.

To compare prompts, hold the pairs, endpoint and model revision fixed.
Use a human-reviewed subset to measure recall, unsupported findings and
order conflicts alongside request counts and tokens. More calls alone do
not establish better recall.

## Set up the worker

Both shared stages use contract version 1 and plan one CPU task each.
The stage defaults are `judge: offline` and `ai_summary: false`.
This computes coverage, task outcomes and usage changes with no model.
The three example workflows explicitly enable inference. For an offline
pass, start with the overall workflow, select those defaults and omit
prompt overrides.

For `judge: arena`, the worker needs NeMo Gym's ATIF exporter, Arena Judge,
its component dependencies and `aiohttp`. The
[finance worker instructions](../../projects/finance/docs/trace-observations.md#pairwise-research)
pin the public Gym revision and explain how to isolate this environment.
The judge runs through Gym's Python interface. A separate Arena service
is unnecessary. The analysis stages have no dependency on a trace viewer
or a detector service.

Configure the following values in the worker environment for inference.
Keep secrets out of workflow YAML, prompts and command lines.

| Worker variable | Value |
| --- | --- |
| `TRACE_JUDGE_URL` | HTTPS API base ending in `/v1`, or loopback HTTP for local tests |
| `TRACE_JUDGE_MODEL` | Model ID on an OpenAI-compatible chat completions endpoint with JSON object support |
| `TRACE_JUDGE_KEY` | Bearer credential supplied by the operator |

Review data handling before enabling inference. The pair judge receives
the task input, instructions, tool definitions, output constraints and
observable agent steps including arguments and tool results. The adapter
omits separate grading fields, model identity, token counts and ATIF
reasoning content. Visible text can itself contain sensitive data or
identify the model. Use an endpoint approved for that data. Generated
reports can also contain sensitive observations.

## Select inputs

Use completed NVFlow Gym collection roots above `jobs/`, each with a
verified rollout and metrics bundle. Give every stage its own fresh output
directory outside the inputs. Adjust paths in a workflow copy, then inspect
the plan on the analysis target before running it.

```bash
nvflow plan --workflow finance:eval/trace-comparison --cluster trace_eval
nvflow plan --workflow finance:eval/trace-study --cluster trace_eval
```

| `mode` | Collections | Interpretation |
| --- | --- | --- |
| `models` | `baseline`, `candidate` | Reference and learner. Either can demonstrate the stronger behavior. |
| `checkpoints` | `baseline`, `candidate` | Earlier and later checkpoints. Look for gains and regressions. |
| `repeats` | `candidate` only | Independent attempts by one learner. Look for inconsistent execution. |

Across collections, matching requires the same task index, task ID when
present, visible request and rollout index. Changed tools or instructions
can reduce overlap. Within one collection, the worker pairs passes with
failures first, then pairs remaining attempts in rollout order. Each
attempt is used at most once. This selection favors contrasts. Avoid
interpreting side preferences in this mode as a model ranking.

Masked attempts are excluded. A normalized reward of 1 is a pass, 0 is a
failure and a score in between is partial credit. Missing or out-of-range
scores, flagged judge errors, skipped verification and unresolved rubrics
count as unknown. Partial credit does not qualify as a learner success.
Check the benchmark's reward definition before interpreting these labels.
The report retains valid scores and computes both means and their difference
over the same pairs with two scores. The pair judge never sees those grades.

## Configure a stage

Choose one [English rubric](../../nvflow/integrations/nemo_gym/trace_prompts.py)
with `dimension`. The defaults cover `discovery`, `overall`, `planning`,
`tool_use`, `instruction_following`, `recovery`, `evidence` and
`verification`. Discovery permits a finding without a winner and a
`no_finding` result. Overall requests a cited observation or an explicit
abstention for each of the six aspects.

Use a custom dimension and `prompt` to test a new hypothesis. This
standalone stage looks for a specific failure after a successful lookup.

```yaml
stages:
  result_reuse:
    uses: nemo_gym.analyze_traces
    contract_version: 1
    container: nemo-gym
    mode: models
    collections:
      baseline: /workspace/reference
      candidate: /workspace/learner
    output_dir: /workspace/reviews/reuse
    judge: arena
    dimension: result_reuse
    prompt: >-
      When a lookup succeeded, did either agent repeat it after the answer
      was already available? Check whether the source, freshness requirement
      or query changed. Look for cases where repeating the call was necessary.
    sampling: tool_gap
    max_pairs: 30
    max_input_chars: 128000
    oversize_policy: compact_tool_results
    concurrency: 2
    ai_summary: true
    summary_prompt: >-
      Identify when reuse is safe. Include a counterexample and propose a
      controlled experiment on fresh tasks with both stable and stale data.
pipeline_stages: [result_reuse]
```

A prompt replaces the rubric and keeps the output schema and evidence
rules. Each override can contain up to 4,000 characters. For multiple
stages, assign unique dimensions, disable their individual synthesis and
list their output directories in `nemo_gym.summarize_traces.reports`.
Declare the producing stages in `dependencies`. The summary stage takes
its own `prompt`. It can also read a single completed report, so a new
synthesis prompt need not rerun pair judgments.

`max_pairs` defaults to 50 per stage. The default `random` ordering uses
a deterministic hash, so identical settings and inputs select the same
pairs. `outcome_change` prioritizes differences between known outcome
categories (pass, partial, fail). `tool_gap` and
`token_gap` prioritize absolute differences in tool calls and agent output
tokens. Remaining slots are filled in hash order for equal priorities.
Targeted samples are useful for finding cases and biased for estimating
prevalence. Set `concurrency` from 1 to 32 pairs per stage, with up to two
simultaneous requests per pair. Budget across concurrent stages.

## Read the report

- **report.html** opens locally. Follow a finding's pair link and expand
  the pair to see source lines, ATIF step IDs and the proposed test.
  The report shows up to 100 pairs plus any additional cited pairs.
- **pairs.jsonl** contains every match, usage values, outcomes, review
  status and citations. Source line numbers are one-based in each
  analysis job's `outputs/rollouts.jsonl`.
- **summary.json** records prompt and deployment fingerprints, selection,
  coverage, counts, deltas, synthesis status and the exact example keys.
- **completion.json** records artifact hashes. Repeating an identical run
  verifies and reuses its completed files. Choose a fresh directory after
  changing inputs, settings or the deployment behind a model alias.

A pair preference counts only if both orders agree after reversal and both
cite existing agent steps. A tie, an unranked discovery, missing evidence,
an invalid reply and an order conflict are distinct. Only the preference
is checked for agreement. The observations shown come from the first
ordering. Verify the claims against source events. A valid citation
establishes that the step exists, without proving the interpretation.

The worker skips truncated output, open tool calls and unknown ATIF conversion
issues. It preserves refusals and malformed tool arguments that Gym can
still represent, including errors followed by successful recovery.

### Long traces and review coverage

`max_input_chars` defaults to 128,000 characters across the serialized task
and both trajectories. Allow room for the rubric, chat template and output
when sizing the budget for the judge's token window. The shared stage
defaults to `oversize_policy: skip`. The Finance examples opt into
`compact_tool_results`. When a pair exceeds the budget, this setting keeps
the start and end of long tool results with an explicit omission marker.
Both sides use the same cutoff. The task, messages, tool calls, arguments
and ATIF step IDs stay intact. If the pair still exceeds the budget it is
recorded as `input_too_large` without calling the judge. Inspect
`original_chars`, `input_chars` and `excerpted` in the per-pair review.

Before interpreting preferences, compare `stats.dimensions.<name>.completed_outcomes`
with `stats.outcomes`. For example, nine completed reviews of pass/pass pairs
out of 50 sampled pairs give no evidence of preference on failures. Check
excerpted evidence against the original observations before using it.
Use a fresh output directory when rerunning with a different budget or policy.

Synthesis uses
counts over the full matched population and a bounded selection of complete
reviews, rotated across dimensions, preferences and outcomes. It budgets
80,000 characters for examples and 96,000 for the full data message.
These limits count characters. Check the judge's token context separately.
Each finding must cite supplied examples. Several dimensions on one pair
still represent one pair. Inspect `synthesis.status` before using a report.
If synthesis failed, rerun the summary stage on the saved comparison with
a fresh output directory.

## Choose the next experiment

In models mode, `reference_use: analysis_only` is the default. A closed
reference can reveal a skill worth eliciting from the learner. Look for
a passing learner attempt on the same task and check whether it actually
demonstrates that skill. If so, collect independently verified learner
demonstrations on new training tasks. Otherwise test an intervention
that might elicit the behavior before considering self-distillation.

Set `reference_use: distillation` only when the reference is eligible for
that use. This changes the synthesis guidance. Neither stage creates
training examples or launches training. Compare each intervention with a
matched control on held-out tasks and track both reward and cost.
