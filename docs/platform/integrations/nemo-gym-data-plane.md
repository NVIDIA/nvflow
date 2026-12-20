# NeMo Gym as NVFlow's Data Plane

NVFlow uses NeMo Gym as the shared rollout data plane for benchmark evaluation,
training-data collection, and post-hoc rejudging. NVFlow remains the control
plane: it owns workflow composition, Slurm resources, dependencies, outer data
chunks, endpoint placement, provenance, and completion evidence.

This boundary deliberately keeps benchmark eval and GRPO as different
user-facing workflows while avoiding separate rollout implementations.

## Terminology

Gym's `gym eval` command namespace is broader than NVFlow's finance eval
workflow. `gym eval run` is Gym's generic agent/environment rollout command and
works with benchmark, training, or custom datasets.

NVFlow exposes an opt-in shared stage suite under `nvflow.stages.nemo_gym`:

- `prepare_benchmark` invokes native benchmark preparation and rendering;
- `collate` attaches Gym agent routing to project datasets;
- `render` renders project prompt templates and their tools into Gym rows
  ([Render prompts](#render-prompts));
- `collect` produces canonical rollout/profile/health bundles;
- `build_training_dataset` publishes profiled and selected training records;
- `rejudge` applies another verifier or judge without rerunning the policy;
- `compare` compares two validated completed bundles;
- `train_validation_split` splits each environment's training data for
  [NeMo-RL GRPO](../../guides/training-stages.md).

Projects select only the shared stages they need under project-owned names:

```yaml
stages:
  prepare_data:
    uses: nemo_gym.collate
    # ...
  collect_rollouts:
    uses: nemo_gym.collect
    # ...
  rejudge:
    uses: nemo_gym.rejudge
    # ...
```

Shared use is opt-in and visible next to configuration. A custom project stage
is an explicit alternative: replace the shared alias with
`project:python.module:StageClass` in that workflow or child override. No
global stage identity is involved.
Use `nvflow list-stage-types` and `nvflow stage-type-info nemo_gym.collect` to
discover the curated catalog.

The shared collector consumes explicit project configuration:

```yaml
contract_version: 1
output_dir: /workspace/outputs/my-project/rollouts
container: nemo-gym
vllm_container: vllm
rollout:
  num_repeats: 4
  num_chunks: 2
  dependent_jobs: 0
  models:
    policy:
      deployment: nvflow
      model: /hf_models/my-model
      num_gpus: 4
environments:
  my_environment:
    enabled: true
    input_data: /workspace/outputs/my-project/prepared/train.jsonl
    output_name: my-environment
    config_paths: [resources_servers/my_environment/configs/my_environment.yaml]
    agent_name: my_environment_agent
dataset_selection:
  mode: all
  unprofiled_samples: separate
```

`vllm_container` is the cluster-config container key for an NVFlow-managed
vLLM endpoint. External and Gym-local endpoints do not require it.

An empty `input_data` file fails the collection unless
`rollout.allow_empty_input` is `true`. Then the collection completes empty: it
skips Gym's analysis, writes the analysis files empty, and still runs a
`report` extension. The option can't be combined with dataset selection or
blade.

Projects override supported fields in YAML. When a project needs different
task topology or semantics, it replaces the shared alias with
`uses: project:python.module:StageClass` and implements its own stage through
the typed operation facade.

Projects may configure a versioned, packaged Python report worker:

```yaml
extensions:
  report:
    contract_version: 1
    module: my_project.build_rollout_report
```

`report` runs after native profile and health analysis for collect and rejudge.
The module travels with packaged project worker code and executes inside the
selected container; it is not an arbitrary platform callback. An optional
`options` mapping reaches the module as `--options` JSON and is part of the
analysis identity, so changing it reruns the report. A report worker produces
derived files, such as the pass/fail split below, not metrics: those belong in the
benchmark's Gym environment (see [`nvflow_metrics.json`](#nvflow_metricsjson)).

## Deployment ownership

Policy and judge roles use the same endpoint contract.

### `deployment: gym`

Gym starts `local_vllm_model` in the rollout allocation and owns its lifecycle.
NVFlow still declares the GPUs and validates that TP × PP × DP matches
`num_gpus`.

```yaml
models:
  policy:
    deployment: gym
    model: /hf_models/Qwen/Qwen3-4B
    num_gpus: 4
    gym_model:
      uses_reasoning_parser: true
      vllm_serve_kwargs:
        tensor_parallel_size: 4
        reasoning_parser: qwen3
```

### `deployment: nvflow`

NVFlow starts the server in the same Slurm job as the Gym client, or as a
separate Ray Job, and passes its dynamic URL to Gym.
`server_type` selects `vllm` or `sglang`; `container` may override the matching
cluster alias. `gym_model.vllm_serve_env_vars`, strings or numbers, are
exported as literal values on every node of that server.

```yaml
models:
  judge:
    deployment: nvflow
    server_type: vllm
    model: /hf_models/openai/gpt-oss-120b
    num_gpus: 4
```

With `server_nodes` above 1, a vLLM server spans its nodes through Ray, so its
image needs Ray. For an image without Ray, `distributed_executor_backend: mp`
in `vllm_serve_kwargs` uses vLLM's own multi-node mode: every node runs `vllm
serve` with its rank and the first node's address, and every node but the first
also passes `--headless`. On a supplied Ray cluster, NVFlow starts one process
per node in a placement group and runs the same commands, each with the server's
`vllm_serve_env_vars`.

```yaml
models:
  policy:
    deployment: nvflow
    model: /hf_models/large-model
    num_gpus: 4
    server_nodes: 2
    gym_model:
      vllm_serve_kwargs:
        distributed_executor_backend: mp
```

### `deployment: external`

Neither Gym nor NVFlow launches the endpoint. Gym uses `base_url` and the
optional key named by `api_key_env`.

```yaml
models:
  judge:
    deployment: external
    model_type: openai_model
    model: gpt-5
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
```

Policy-as-judge is not a deployment mode. Omit `models.judge` and use Gym's
native environment route:

```yaml
judge_model_server:
  name: policy_model
```

Model request parameters and environment-specific Gym overrides remain in the
workflow YAML for every deployment mode, and NVFlow passes them to Gym
directly. Each Gym job writes the small config that binds its own datasets and
judge; those files are generated runtime artifacts, not source configuration.

## Native lifecycle

Benchmark and training datasets use the same native sequence:

1. `gym env validate` checks component composition.
2. `gym env prefetch` builds component environments, normally while building
   the `nemo-gym` and `nemo-rl` images.
3. `gym eval prepare` prepares a registered benchmark when applicable.
4. `gym dataset render` materializes a prompt template when raw rows are not
   already in Responses API form.
5. `gym dataset collate` validates datasets and stamps `task_source`; Gym
   resolves the runtime agent from that source and the active config.
6. `gym eval run --resume` starts the configured fleet, expands repeats,
   dispatches missing rows, persists failures, and shuts the fleet down.
7. `gym eval aggregate` merges chunk outputs and asks each environment for its
   benchmark-specific aggregate metrics.
8. `gym eval profile` produces per-task, per-agent, and per-repeat reward
   summaries when multiple repeats exist.
9. `gym eval health-check` audits canonical trajectory and model-call evidence.
10. `gym eval reverify` optionally applies another stateless verifier to
    existing rollouts.
11. `gym eval compare` compares source and output after every rejudge and
    remains available independently for other compatible completed runs.

Registered Gym benchmark folders are convenient for preparation and discovery,
not a requirement for rollout execution. A custom environment can run when its
model, agent, resource-server, dataset, and optional sandbox configs are
available through `config_paths`.

## Add a project environment

1. Reference an existing provider-owned Gym config directly through
   `config_paths`. A genuinely new environment owns one complete Gym config
   beside its component implementation; it does not require an NVFlow
   registration or a second descriptor.
2. Add an `environments.<name>` entry with `input_data`, `config_paths`, and
   `agent_name`. Dataset collation uses `source_data` instead of `input_data`.
   `enabled` defaults to `true`, and `output_name` defaults to the map key; omit
   both unless changing those defaults.
   NVFlow asks the pinned Gym runtime to resolve the selected agent's
   implementation and resources-server route. Do not duplicate those
   provider-owned identities in project config.
   The generated `gym_binding.json` records the resolved identities for
   diagnostics; it is an output artifact, never an authored input.
3. Put environment-specific policy/judge, request, Gym, timeout, sandbox, and
   BLADE settings in that entry. Keep shared defaults under `rollout`. Treat the
   provider config as authoritative for agent, resource-server, and model-server
   inventory; inline `gym` values should tune leaves, not delete or reconstruct
   that topology.
4. Validate locally with `nvflow validate -e <name>`, inspect the effective
   configuration with `nvflow show-config`, run a static
   `nvflow plan -e <name>`, and compose
   changed maintained environments with `gym env validate` in the pinned Gym
   image.
5. Start with a small `max_num_samples`, two repeats, and one chunk. Validate
   canonical completion, profile/health output, and live resume before enabling
   the environment in a larger workflow.

Large projects may keep one environment mapping per YAML file behind an
explicit index instead of growing one workflow mapping:

```yaml
environments:
  finance-sec-search: finance-sec-search.yaml
  swebench-verified: swebench-verified.yaml
```

Each indexed file declares a matching top-level `environment` identity.
`load_environment_catalog(index_path, boundary=...)` rejects duplicate names,
missing or escaped files, identity mismatches, malformed YAML, and non-finite
data, then returns the ordered mappings and a semantic SHA-256 digest. It never
scans directories or imports plugins.

The singular `environment:` field is only the self-identity check for this
opt-in sharded catalog. Inline workflow mappings do not use it. The plural
`environments:` map and `--environment`/`-e` selector remain NVFlow's public
execution and fan-out axis; `_environment` is internal selection transport and
must not be authored.

Credentials and cluster mounts remain operator-owned. A project-specific cache
warmer or report can be placed before or after the shared stages without
changing them.

The same contract can describe coding environments such as SWEbench Verified,
SWEbench Pro, and DeepSWE: their benchmark and sandbox-provider files are
`config_paths`, their OpenCode instance is `agent_name` (Gym resolves its
implementation), and
DeepSWE's host-routable endpoint requirement is a leaf
`gym.use_absolute_ip: true` override. Runtime sandbox deployment and image
prefetch remain operator concerns, not new NVFlow stage types.

## Scheduler tasks inside a rollout stage

One user-facing eval or `collect_rollouts` stage expands into the following
tasks.

### Rollout chunk tasks

Each chunk:

- validates a deterministic source/config fingerprint;
- validates completion evidence and exits before Gym work when it is reusable;
- starts Gym-, NVFlow-, or externally owned endpoints as configured;
- starts Gym agent, resource-server, tool, and sandbox components;
- runs every `num_repeats` value through `gym eval run --resume`;
- records canonical successes and failure sidecars;
- keeps the row Gym selected for each rollout;
- validates counts and writes task-local `completion.json`.

Gym appends to a chunk's `rollouts.jsonl`. When it re-judges an answer whose
judge reply it could not grade, or runs a rollout again, it adds a row for a
rollout that already has one and selects the later row. Once Gym finishes, a
rollout with more than one row keeps only the one Gym selected, so the
completion check, the merge and analysis read one row per rollout. When the
outcome Gym selected is in `rollouts_failures.jsonl` (a failure or an
omission), the rollout's rows stay and the completion check refuses the chunk.
Gym's full log moves to `rollouts.jsonl.gym-log` beside it and moves back
before Gym runs the chunk again. To run a Gym tool on such a chunk yourself,
work on a copy of its `outputs` folder with the log moved back to
`rollouts.jsonl`; moving it back in place makes NVFlow run the chunk's job
again. A chunk in which no rollout has more than one row is left as it is.

`num_chunks` is NVFlow's outer Slurm parallelism. `num_repeats` remains inside
Gym, so adding repeats does not multiply endpoint deployments.

A chunk's client watches the policy and judge servers NVFlow starts for it,
with the health check GRPO training uses: `/health` every two minutes, where a
check that gets no answer in 60 seconds fails. The checks count once every server
it watches has answered, the policy's apart from the judges'. After five failed checks in a
row of every judge, the client stops Gym and exits with status 91; after five of
its policy, with status 92, or 91 if the judges reach five at the same check.
NVFlow's statuses are apart from Gym's own. Either way the next follow-up job, if
any, resumes the chunk. That catches a server that hangs as well as one that
exits. Hosted and Gym-deployed models are not watched.

The fingerprint covers what can change an answer: the input and its split,
repeats, prompts, tools, containers, sampling, Gym settings, and each model, how
it loads its weights, and how it generates. A resumed run keeps its answers when
only how they are produced changes: `num_samples_in_parallel`, `dependent_jobs`,
`judge_servers`, a server's GPUs and nodes, the vLLM settings that size and schedule it
(parallelism, batching and memory, compilation and CUDA graphs, prefix caching
and chunked prefill, autotuning, and logging), `vllm_serve_env_vars`, and
`model_endpoint_readiness_timeout_seconds`. A rejudge follows the same rule.

A change to Gym's own settings alone, the environment's `gym:` overrides, is Gym's
to judge when the Gym that wrote a chunk's rollouts checks settings on resume:
such a Gym leaves its run manifest, `rollouts_manifest.json`, beside them. NVFlow
then lets the unfinished chunk resume, and Gym resumes it after an operational
change, such as a timeout, or refuses a change that alters answers, naming the
setting. A finished chunk runs once more: its servers start, Gym finds nothing
left to answer, and NVFlow records the new settings. Without that run manifest,
as with Gym 0.7.0, a change to Gym settings is refused, as is any change to the
settings NVFlow owns. A rejudge keeps the strict rule, since
`gym eval reverify --resume` does not check settings.

A run recorded by an earlier NVFlow version resumes while its settings are
unchanged. If it is resized later, its finished chunks start their servers once
more before Gym finds nothing left to answer. An earlier version treats a
rejudge that this version resumed as stale and starts it over.

NVFlow defaults an omitted Slurm dependency type to `afterok`. When
`dependent_jobs > 0`, it overrides only continuation attempts and their
analyze job to `afterany`, allowing resume after a timeout while keeping the
first attempt fail-closed against prior stages. The analyze job also uses
`afterany` when a collection job has more than one group, such as judges served
beside the policies: such a job ends CANCELLED even when it succeeds, and the
analyze job checks each chunk's completion itself.

### Chunks that share judges

A judge NVFlow starts (`models.judge.deployment: nvflow`) is shared by the
chunks: `rollout.judge_servers: N` starts N judges, and unset starts one per
chunk. With K chunks, NVFlow plans the fewer of K and N jobs, each with an even
share of the chunks and the judges. Every chunk keeps its own policy server,
with its Gym client on the policy's nodes, and sends its judge calls to its
job's judges. With more than one, Gym spreads a client's rollouts across them,
starting with the judges that answer within 10 minutes of the first, and moves
them off a judge that fails; the job ends if none of them answers within the
environment's `model_endpoint_readiness_timeout_seconds`, or an hour without
it. An environment whose judge is hosted or Gym-deployed ignores
`judge_servers`, since NVFlow starts no server to share, and the plan says so.
A judge that needs more capacity can also be made bigger instead: more nodes
(`server_nodes`) and vLLM's `data_parallel_size` serve several copies behind
one address.

| Chunks, judges | Jobs | Each job |
|---|---|---|
| 4, unset | 4 | 1 policy server and 1 judge |
| 10, 2 | 2 | 5 policy servers and 1 judge |
| 5, 2 | 2 | 3 policy servers and 1 judge, then 2 and 1 |
| 2, 5 | 2 | 1 policy server and 3 judges, then 1 and 2 |

A job ends only when what all of it depends on is gone; any other server that
stops, or a Gym client that fails, takes only its own share with it:

| Job | One policy server stops | One judge stops |
|---|---|---|
| Several policy servers, 1 judge | its chunk stops; the others carry on | the job ends |
| 1 policy server, several judges | the job ends | Gym reroutes; the job carries on |

nemo-run's batch script ends a job about 20 to 40 seconds after any of its steps
ends, so a server's step stays up, idle, after its server exits, and records the
exit, which the clients act on within about 15 seconds. A chunk that is done,
whose policy is gone, or whose Gym client fails waits for the job's other
chunks, so a policy that never answers
at startup stops only its chunk once Gym gives up on it. The job's next
follow-up job resumes every chunk left, with the same chunks and judges, so a
done chunk's policy idles there. A Gym client that hangs while its servers
answer holds its job until the time limit. Running the stage again regroups
only the chunks left and starts judges in proportion, at least one: 4 chunks
left from 24 chunks and 6 judges run in one job with one judge. Gym's
route-around is on in every job with a judge, one included, so a chunk resumes
in whatever job it lands, and `judge_servers` can change between launches. With
several judges, a judge call that cannot connect fails after Gym's 8 retries, a
few seconds, so its session can move to another judge. With one there is
nowhere to move it, so the call keeps retrying the judge without limit, as
without route-around: a judge that dies ends the job, and the follow-up job
grades the call again. Gym refuses to resume a run whose chunks NVFlow
collected before route-around was on; finish such runs first or start them
fresh.
With a hosted policy, every client runs beside the job's first judge. On a
supplied Ray cluster each server is its own Ray Job: a judge stops after the
last of its clients ends, and a client that fails does not stop the others.

### Job 1: analyze rollouts

After every chunk succeeds, one CPU task:

- revalidates source/config identity and every chunk marker;
- atomically joins the chunks' rollouts, materialized inputs and failure
  sidecars;
- runs native aggregate on the joined rollouts for metrics only
  (`merge_shards=false`), then profile and health-check;
- writes `analysis/nvflow_metrics.json` (below);
- runs an optional project-packaged report worker;
- runs optional BLADE analysis under the same job;
- validates all analyzed artifacts and writes task-local `completion.json`.

A one-chunk run aggregates before its original Gym fleet shuts down. A
multi-chunk run starts only lightweight CPU Gym head/agent/resource proxies for
global aggregation; it does not relaunch policy or judge inference models.

The pinned Gym profiler still reads the canonical run files in one process.
NVFlow's chunking, completion validation, shuffle, and dataset-selection joins
are disk-backed or bounded, but campaigns must size a single environment output
for the profiler's available CPU memory until Gym provides streaming profiling.

### `nvflow_metrics.json`

Gym is the source of truth for metrics. `outputs/rollouts_aggregate_metrics.json`
holds every metric Gym or the environment computes, and its keys vary with the
environment and the run. `analysis/nvflow_metrics.json` copies each of its entries
as Gym wrote it, except the per-task `group_level_metrics`, which stay in Gym's
file, and records that file's path and SHA-256. Under each entry's `nvflow` key it
adds only what Gym records for each rollout but does not aggregate:

- `mean/tool_calls` and `mean/tool_calls/<tool>`: function calls per rollout, by
  tool. A name outside the tools the response lists counts as
  `invalid_tool_call`; a response that lists none keeps every call's name.
- `mean/steps`: the agent loop's steps, from `response.metadata`.
- `stop_reason/<reason>/count` and `stop_reason/<reason>/share`: why the agent
  loop ended, from `response.metadata`.

With two or more repeats, each `mean/` key also gets `std_across_repeats/`.
Masked rollouts are left out, as in Gym's means. NVFlow computes no metric that
Gym or the environment provides; when Gym starts aggregating one of these, it
comes out of NVFlow. A rejudge's analyze job writes the same file.

Computing a metric in NVFlow is a stopgap, not a pattern to follow. A benchmark's
metrics belong in its Gym environment, through Gym's `compute_metrics`,
`compute_repeat_metrics` and `get_key_metrics` hooks, so eval-factory and every
other reader of Gym's file get them too.

### Optional BLADE analysis

When `blade.enabled` and `blade.command` are configured, the analyze job
exports:

- `NVFLOW_ROLLOUTS`
- `NVFLOW_MATERIALIZED_INPUTS`
- `NVFLOW_REWARD_PROFILE`
- `NVFLOW_OUTPUT_DIR`
- `NVFLOW_BLADE_OUTPUT_DIR`

The command writes under `jobs/job-1-analyze-rollouts/analysis/blade`. A BLADE-style exploratory report can use
one completed run. Formal calibrated BLADE scoring additionally requires a
benchmark-specific analysis skill, comparable rollout sets, curated golden
reports, metrics, and anchor facts.

### Job 2: build training dataset

After native profiling, an optional CPU task validates native task/agent
identity, flattens each source record with ordered reward/token evidence, and
atomically writes standardized `profiled.jsonl` and selected `train.jsonl`
plus completion evidence.

Selection is explicit. `mode: all` preserves every profiled row for benchmark
or sharing workflows. `mode: scalar_variance` keeps rows whose sample standard
deviation of scalar reward is greater than or equal to `min_std`; component
metrics are unsupported in contract v1. Reward standard deviation uses the
sample convention, while token-length standard deviations use the population
convention over observed non-null token values.

Pass metrics require an explicit success threshold; NVFlow never infers
correctness from a dataset-wide maximum. `unprofiled_samples: separate` excludes
unmeasured rows from the public datasets and records their identities and reason
under job-local diagnostics. `exclude`, `include`, and `error` are explicit
alternatives. Omitting `dataset_selection` disables dataset publication;
`mode: all` enables it without value-based filtering.

`scored_rollouts_metric` names a rollout metric the environment sets true or
positive on the rollouts it scored, such as those whose judge call succeeded.
Only those rollouts then decide a task's reward statistics, pass rate and
selection; a task with none has `n: 0`. Left unset, every rollout counts, and
the selection's payload and fingerprint stay what they were before the key
existed.

Selected records come from the canonical materialized sample; a changed source
row with the same UUID or task index is rejected. Before comparison, NVFlow
applies the same shallow, top-level `responses_create_params` overrides that
Gym used during materialization and removes Gym's synthetic per-repeat seed.
Integrated collect/rejudge stages forward those effective overrides; standalone
`nemo_gym.build_training_dataset` callers set
`responses_create_params_overrides`.

Publication writes root `profiled.jsonl` and `train.jsonl`, a job-local
`selection_report.json`, optional `diagnostics/unprofiled_samples.jsonl`, and
finally job-local `completion.json` under a POSIX lock. Consumers call
`validate_dataset_completion(...)` to verify both dataset hashes, row counts,
the report, and optional diagnostics. Native Gym profile artifacts remain
available for audit and resume; no intermediate `difficulty.jsonl` is required.

## Render prompts

`nemo_gym.render` turns JSONL records into Gym rows with project prompt
templates:

```yaml
stages:
  render:
    uses: nemo_gym.render
    contract_version: 1
    output_dir: ${directories.rendered}
    container: nemo-gym
    installation_command: export PATH=/opt/nemo_gym_venv/bin:$PATH
    renders:
      pool_a:
        input_file: ${directories.split}/pool_a.jsonl
        prompt: project://prompts/agent_template.yaml
```

The template's `user` and optional `system` keys are the prompt. Every other
key, such as `tools` and `parallel_tool_calls`, is first written into each
row's `responses_create_params`, replacing any rendered `input`; a render's
`row_fields` adds fixed fields, such as a `format_verification` verifier, to
every row. Then `gym dataset render` fills the prompt from the row's fields and
fails on a field the row lacks. Each render writes `NAME.jsonl` and `NAME.done`,
which records the digests of the input, template, row fields, and output, so a
rerun with the same inputs skips it. All renders run in one CPU task.

## Split rows by reward

NVFlow ships Gym's `format_verification` environment as
`nvflow/integrations/nemo_gym/configs/format_verification.yaml`. A collection
uses it with that file in `config_paths` (under `{{NVFLOW_CODE_ROOT}}/`) and
`agent_name: sdg_format_verification_simple_agent`. Each row's `verifier`,
added by the render's `row_fields`, sets its reward: `regex` (`verify_regex`,
`verify_min_matches`), or `string_match` (`expected_markers`, `patterns`), which
rewards a reply that holds every marker and no other match of its patterns.

The `split_by_reward` report extension turns a collection into pass/fail
lists, for example when a model checks each record on the
`format_verification` environment:

<!-- doc-check: yaml-excerpt -->
```yaml
    extensions:
      report:
        contract_version: 1
        module: nvflow.integrations.nemo_gym.workers.split_by_reward
        options: {pass_rate: 1.0}
```

The analyze job runs it after merging the rollouts. A rollout succeeds when its
reward is 1.0, and a row passes when at least `pass_rate` of its rollouts
succeed; the default, 1.0, requires all of them. A rollout without a finite
reward, or whose response didn't complete, has no reply, or is masked, counts as
a failure, and `reward_split.json` counts those rows as unscored. It writes `passed.jsonl`, `failed.jsonl`, and `reward_split.json` to
`jobs/job-1-analyze-rollouts/analysis/evaluation/`. Each row is the input row
without the request fields that rendering and Gym added, plus `_reward`, the
mean reward, `_success_rate`, and `_replies`, the model's replies. The job
fails unless every row has one rollout per materialized row, so a partial
collection never reads as verdicts.

## Rejudge

`rejudge` is a separate first-class stage because it may run later with a
different judge, resources, output root, and provenance.

Its task topology mirrors rollout collection:

1. `job-0-rejudge-rollouts` writes a task-local canonical bundle, behavior
   manifest, logs, and completion record.
2. `job-1-analyze-rollouts` runs profile, health-check, evaluation or reward
   analysis, optional BLADE, and native comparison before publishing its
   completion record.
3. A workflow may append `job-2-build-training-dataset`.

This prevents GPU-backed judges from sitting idle during profile/report work.
Live planning prunes the judge task only after validating artifact hashes,
behavior identity, and source-completion linkage on the target filesystem. If that
validation is unavailable or fails, a guarded judge task remains; it removes
invalid completion records before resuming same-behavior partial output. If analysis
is retried after the canonical marker exists, it validates and reuses the bundle
before rerunning enabled analysis and comparison.

For a verifier Gym declares `STATELESS`, NVFlow delegates to
`gym eval reverify`. The maintained finance verifiers are currently marked
`UNKNOWN`, so NVFlow uses its audited fallback while preserving the same
canonical outputs, resume, aggregate, profile, health, BLADE, and
dataset-selection contracts. With `verification.unique_prompts: true`, the
fallback starts each answer's last user message with a unique line, so a judge
prompt built from that message differs from any earlier request's after the
template's fixed text. An answer whose verification Gym reports as failed is
verified again with a new line; a reply Gym scores without a failure, such as
one with no rating, is kept. Saved records keep the question unchanged; the
setting is part of the rejudge's fingerprint.

Eval rejudge normally preserves all rows. GRPO rejudge may apply the same
explicit shared selection policy and become the source consumed by the final
train/validation split.

## Resume and completion

Gym owns row-level resume and retries. `gym eval run --resume` skips completed
`(_ng_task_index, _ng_rollout_index)` pairs and retries missing or failed rows
up to the retry cap Gym saves when a run starts (three attempts by default).
`dependent_jobs` only adds chained jobs and never changes that cap, so it may
change between launches of a resumed run.

NVFlow owns scheduler-level resume:

- submitted chunk and rejudge tasks validate their own completion evidence
  before starting Gym or model endpoints;
- partial same-behavior work delegates row selection to Gym resume;
- a collection whose Gym fleet exits before writing a rollout, for example when
  another process takes a server's port during startup, starts again on a new
  head port, up to three attempts; so does the analysis job's aggregation
  environment when it exits before its servers are ready;
- manifests fingerprint source content, model and judge settings, sampling,
  environment overrides, repeats, and chunking, but not how servers are sized
  or scheduled;
- rejudge behavior state also binds the validated source completion digest;
- changed semantics reject stale output instead of silently reusing it;
- final and chunk `completion.json` records contain content hashes and counts, and those
  counts must equal the manifests' selected rows multiplied by repeats.

Static plans retain the worst-case topology. Live planning hashes the current
artifacts and prunes only content-validated chunk or judge work; marker
existence alone is never sufficient. Invalid markers remain scheduled and are
repaired only inside submitted jobs.

## Observability and trajectories

Gym's persisted trajectory capture is enabled with native config:

```yaml
observability_enabled: true
model_call_capture_dir: /absolute/output/path/jobs/job-0-collect-rollouts/outputs/captures/model-calls
```

`ng_trajectory` is more than a reasoning trace. It can include ordered agent
turns, exposed reasoning, model requests/responses, tool observations,
judge/verifier calls, token counts, latency, retries, and capture gaps.

Capture is useful for health checks and BLADE analysis but increases storage
and may retain sensitive prompt/tool content. Enable it by default for smoke and
diagnostic runs; make an explicit retention decision before large production
runs. Token-ID capture is a separate training feature and is not required for
ordinary evaluation.

## Output layout

Gym-owned sibling basenames remain unchanged, but every native artifact lives
under the logical job that produced it:

```text
<environment-output>/
├── profiled.jsonl                    # when dataset_selection is enabled
├── train.jsonl                       # selected training dataset
└── jobs/
    ├── job-0-collect-rollouts/
    │   ├── chunks/chunk-N/
    │   │   ├── outputs/
    │   │   ├── attempts/attempt-N/logs/            # without a judge NVFlow serves
    │   │   ├── manifest.json
    │   │   └── completion.json
    │   └── groups/group-N/attempts/attempt-N/logs/   # with one
    ├── job-1-analyze-rollouts/
    │   ├── outputs/
    │   ├── analysis/{evaluation,blade,compare}/
    │   ├── logs/
    │   └── completion.json
    └── job-2-build-training-dataset/
        ├── diagnostics/unprofiled_samples.jsonl
        ├── selection_report.json
        ├── logs/
        └── completion.json
```

Rejudge replaces job 0 with `job-0-rejudge-rollouts`. Only applicable jobs and
directories are created. Eval and SDG ordinarily stop after job 1; GRPO and
post-training dataset publication add job 2. Old flat output trees are rejected
and must be replaced with fresh output roots.

## What NVFlow intentionally retains

NVFlow keeps only behavior not owned by Gym:

- deterministic outer chunking and Slurm dependency graphs;
- GPU/node/container accounting and endpoint placement;
- guarded resume and content-validated completion markers;
- project path/provenance packaging;
- optional project-specific source enrichment and reporting;
- standardized, explicitly configured profile normalization/selection.

NVFlow should not implement a second row-level resume engine, generic rollout
collector, generic aggregate/profile/health implementation, or judge lifecycle
when the pinned Gym CLI already provides it.
