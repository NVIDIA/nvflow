# Reinforcement learning

Two workflows train the student, Nemotron 3.5 Super VL, with GRPO on generated tasks. Each update takes 32
tasks, samples 8 answers to each, has a hosted judge grade every rubric criterion of every answer, and makes
one optimizer step on the rewards; a run is 64 updates. Both use the tasks of either
task-generation workflow in the same way.

| Workflow | The model gets | Context | Output | Settings |
|---|---|---|---|---|
| `rl/grpo` | page text and page images of the document in the prompt; one turn | 262,144 tokens | 32,768 tokens per answer | `configs/rl/grpo.yaml` |
| `rl/grpo_opencode` | the PDF in a sandbox, as an OpenCode agent with shell, Python and image tools; 40 steps | 131,072 tokens | 32,768 tokens per model call | `configs/rl/grpo_opencode.yaml` |

`rl/smoke` and `rl/smoke_opencode` run 2 updates to check a cluster.

**The trainer image is built from this project.** It is the public NeMo-RL 0.8.0 release with two patches;
see [The trainer image](#the-trainer-image). `rl/smoke` has run on it ([smokes.md](smokes.md#results)); a
full run has not: read [Not verified](#not-verified) before the first one.

## Inputs

| Input | Workflow key | What it is |
|---|---|---|
| Tasks | `task_file` | `selected-tasks.jsonl`, written by the `filter` stage of task generation ([sdg.md](sdg.md)): the tasks that passed the task criteria, in NeMo Gym's GDP.pdf row format |
| Task order | `first_pass`, `decisions` (optional) | `first_pass: shuffled` (the default) shuffles every pass over the tasks. With `in_order` the first pass is in file order, or easiest first when `decisions` names `decisions.jsonl` of the same stage, which holds the student's reward on each answer; later passes are shuffled |
| Documents, `rl/grpo` | `documents_dir` | the folder the tasks' `document_manifest` paths are relative to. The manifests that `documents/prepare` writes are absolute, so they are found wherever this points |
| Documents, `rl/grpo_opencode` | `documents_dir` | a folder that holds every task's PDF. NeMo Gym copies a PDF into the sandbox only from inside this folder, so a task whose `source_pdf` is elsewhere is refused |
| Start checkpoint | `start_checkpoint` | a Hugging Face folder as the job sees it, the public weights or a fine-tuned checkpoint, with the model's `chat_template.jinja` in it |
| Output folder | `run_dir` | training file, logs and saves |
| Trainer image | cluster config | the `nemo-rl` role under `containers`, pointing at the image built from `dockerfiles/Dockerfile.nemo-rl` |
| NeMo-RL checkout | `nemo_rl_dir` | where NeMo-RL is inside that image (default `/opt/nemo-rl`); the trainer is started from there |
| Setup | `setup` (optional) | a shell command run before the trainer, for example to set cache folders your image expects |
| Judge access | cluster config | `NVIDIA_API_KEY` under `env_vars`, as for [evaluation](eval.md). The judge is `openai/openai/gpt-5.6-luna`; change `judge_model` in the settings file for another endpoint |
| Sandbox, `rl/grpo_opencode` | `sandbox_image`, `apptainer` | the sandbox image of `eval/benchmark_opencode`, and the Apptainer program that starts it |

The first stage, `tasks`, writes the training file from the task file (`nvgdp_pdf.rl_tasks`): it names the
NeMo Gym agent on every row and, for `rl/grpo_opencode`, puts the PDF's sandbox path into the request and
makes `source_pdf` relative to the documents folder. The second stage, `train`
(`nvgdp_pdf.stages:RLTrainingStage`), starts NeMo-RL's own entry point inside your image with the
settings file and the paths of this run. NVFlow's shared stage `nemo_rl.grpo` is not used: it always starts
one fixed entry point in the image under the key `nemo-rl`.

For Slurm, set `stages.train.stage_kwargs.sbatch_kwargs` in a private workflow to request the
host memory your batch needs. Each job in the training chain gets the same options. For example,
on a partition with at least 900 GiB available per node you can request the following.

```yaml
stages:
  train:
    stage_kwargs:
      sbatch_kwargs:
        mem: 900G
```

The full-batch run reached its 600 GB limit. Size the request for your own nodes and workload.
Omitting the mapping leaves the cluster defaults unchanged.

## The trainer image

The trainer is the public NeMo-RL 0.8.0 release with two patches that this project carries.
`dockerfiles/Dockerfile.nemo-rl` builds it on `nvcr.io/nvidia/nemo-rl:v0.8.0`, applies the patches, and
installs the GDP.pdf environment, so training jobs install nothing at run time.

| Patch | Applies to | What it adds |
|---|---|---|
| `patches/nemo-rl-v0.8.0.patch` (9 files, +512/-10) | NeMo-RL 0.8.0 | The rollout servers load the vision encoder's final LayerNorm (in vLLM since 0.32.0; the release ships 0.29.0). Advantages use one baseline per group of answers to a task. Page images go to the trainer's processes in bounded pieces. Image positions stay right when a prompt prefix is replaced. Three settings of `configs/rl`: the data loaders' start method, direct checkpoint loading, and no multi-token-prediction head when it is switched off. |
| `patches/nemo-gym-v0.7.0.patch` (7 files, +282/-50) | the NeMo Gym 0.7.0 inside it | The GDP.pdf server's mixed reward and grading options, the judge key read from an environment variable, and retries of judge calls. Without it the server ignores the reward settings and trains on the plain share of criteria passed, with no error. |

From this project folder:

```bash
docker buildx build -f dockerfiles/Dockerfile.nemo-rl -t <registry>/nemo-rl-gdp-pdf:v0.8.0 --push .
```

Convert it for your cluster as the [container guide](../../../docs/maintainers/containers.md) describes
and point the `nemo-rl` role at it in the `containers` of the cluster config you run RL with. NVFlow's other projects expect the stock NeMo-RL image under that role, so keep a separate cluster config for them. The image is about 80 GB.

Checked in the built image, without a GPU:

- both patches apply;
- the LayerNorm fix takes effect on the image's vLLM (the build fails if it stops matching);
- the GDP.pdf server, agent and judge model have their environments;
- `configs/rl/grpo.yaml`, with the values `rl/grpo` supplies, is accepted by the trainer's config model.

Checked with GPUs: `rl/smoke` ran both updates on this image, on 40 GPUs, on short documents and on
documents that fill the context, with rewards from the hosted judge, agreeing log-probabilities after the
weights went to the rollout servers, a save, and a second run that resumed from it
([smokes.md](smokes.md#results)).

Not checked on this image: a full run of 64 updates.

`rl/grpo_opencode` is not covered by this image: the sandbox environment it trains in is in NeMo Gym after
0.7.0. It needs an image built from a NeMo-RL that pins such a NeMo Gym, with the trainer patch ported to it.

## GPU layout

| | Full run | Smoke |
|---|---|---|
| Trainer | 128 GPUs: 4 copies of the model, each on 32 GPUs | 32 GPUs: 1 copy |
| Rollout servers | 64 GPUs: 16 vLLM servers of 4 GPUs | 8 GPUs: 2 servers |
| Job | 192 GPUs; up to 9 jobs in a chain, each resuming from the last save | 40 GPUs; 1 job |

`total_gpus` and `rollout_gpus` must both be whole nodes of your cluster, and the trainer's share a multiple
of 32. The stage turns them into node counts and passes those to NeMo-RL. The job's nodes form one Ray
cluster, which NVFlow starts with the `ray_template` of your cluster config.

## Run

Name the run's inputs in a file beside the workflow (the repository ignores files named `private_*`):

```yaml
# projects/gdp-pdf/workflows/rl/private_failure_smoke.yaml
_base_: smoke.yaml
first_pass: in_order
task_file: /workspace/outputs/gdp-pdf/sdg/full/filter/selected-tasks.jsonl
decisions: /workspace/outputs/gdp-pdf/sdg/full/filter/decisions.jsonl
start_checkpoint: /hf_models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
run_dir: /workspace/outputs/gdp-pdf/rl/failure-smoke
```

```bash
uv run nvflow plan --workflow gdp-pdf:rl/private_failure_smoke --cluster my_cluster
```

```bash
uv run nvflow run --all --workflow gdp-pdf:rl/smoke --cluster my_cluster
```

```bash
uv run nvflow run --all --workflow gdp-pdf:rl/grpo --cluster my_cluster
```

`plan` prints the jobs and GPUs and submits nothing. A training job has the time limit of its partition and
saves before it ends; the next job of the chain resumes from that save. The settings were run with 4-hour
jobs.

Outputs under `run_dir`:

| Path | Contents |
|---|---|
| `tasks/train.jsonl` | the training file, one row per task draw |
| `training/checkpoints/step_<n>` | saves, in Megatron's checkpoint format: every 16 updates, plus the newest two saves for resuming |
| `training/metrics` | TensorBoard files |
| `training/logs` | job logs |

To evaluate a save with [the evaluation workflows](eval.md), convert it to a Hugging Face folder first with
the converter of your NeMo-RL; these workflows do not do that.

## Settings

| Setting | `rl/grpo` | `rl/grpo_opencode` |
|---|---|---|
| Updates x tasks x answers | 64 x 32 x 8 | the same |
| An answer cut off at the output limit | stays in the batch with the reward the environment gives it: 0 when it has no final answer | the same |
| Saves | every 16 updates | the same |
| Learning rate | 1e-6, constant after 5 warm-up steps; Adam, no weight decay, gradient norm clipped at 1 | the same |
| Trained weights | the language model; vision encoder, vision projector and expert router are frozen | the same |
| Reward | half the share of criteria passed + half "every criterion passed" | the same |
| Sampling | temperature 1, top-p 1 | the same |
| Context | 262,144 tokens: 229,376 for the document, 32,768 for the answer | 131,072 tokens per model call |
| Document | page text and up to 200 page images at 150 DPI, shrunk when the prompt does not fit | the PDF, read with tools |
| Agent steps | 1 | 40 |
| Rollout loop | tasks whose answers are ready first; answers up to 2 updates old | rollouts and updates overlap |
| Validation | none; evaluate saves with `workflows/eval` | the same |

The values of `rl/grpo` are those of the reported RL run. To train longer, change `grpo.max_num_steps` and
`policy.megatron_cfg.train_iters` in the config and `task_draws` in the workflow (updates x 32, plus 96).

## Sandbox isolation

In `rl/grpo_opencode` the model runs shell commands. Each session's sandbox is an Apptainer container
started without the host's files and environment (`sandbox.apptainer` in the settings file). It is not cut
off from the network by these settings: run it only on nodes without access to anything the model must not
reach, as described for evaluation in [eval.md](eval.md#sandbox-isolation).

## What a smoke must prove

Each smoke passes when both updates finish, each logs rewards for its rollouts, and a save exists. Before a
full run, also check in its logs that:

1. the trainer loads the checkpoint and runs both updates at full document length without running out of
   GPU memory on one 32-GPU copy;
2. after each update the rollout servers take the new weights, and the trainer and the servers agree on the
   answers' log-probabilities;
3. judge calls succeed and rewards are not all 0;
4. few answers are left out because the document did not fit;
5. a second run of the smoke resumes from the save instead of starting over.

## Not verified

`rl/smoke` has run from these files on short documents and on documents of 82 to 90 pages
([smokes.md](smokes.md#results)): the stage, its command and the Ray start through NVFlow work, and the
five points above held. No full run and no run with tools has been submitted.

- **`rl/grpo` settings.** A full run with the settings of `configs/rl/grpo.yaml` has not been made on
  this trainer image; the smoke changes the values listed in `workflows/rl/smoke.yaml`. The chain of
  follow-up jobs has not been run.
- **Job limits.** NVFlow leaves time, memory and requeueing to the cluster config, so each job takes its
  partition's limit, and a follow-up job that finds the run finished still starts. The settings assume
  jobs of 4 hours.
- **Ray settings.** Ray's ports, object-store size and CPUs per node belong in your cluster config. The
  smoke set the template and the ports ([smokes.md](smokes.md#before-you-run-on-a-shared-cluster)) and
  left the rest at Ray's defaults.
- **Task order.** The training file is written by `nvgdp_pdf.rl_tasks`: every pass shuffled by default
  (`first_pass`).
- **`rl/grpo_opencode`.** Not run. Its settings are those of `rl/grpo` with an OpenCode environment of
  32,768 output tokens per call, 40 steps and a 131,072-token context, and the sandboxes run on the job's
  own nodes. `sessions_in_parallel` is a guess.
- **Run time.** Only the smoke's updates have been timed, so the number of chained jobs (9) is a
  placeholder.
