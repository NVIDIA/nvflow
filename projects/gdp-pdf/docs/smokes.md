# Smokes

Short runs that check each part of the project on a cluster before a full run. Each one uses public
weights and your own documents and endpoint key; the RL smokes also need their trainer image built from this project. Their outputs prove that the part works; their scores
and tasks mean nothing.

| Smoke | Command | What it runs | Size |
|---|---|---|---|
| Documents | `nvflow run --all --workflow gdp-pdf:documents/prepare --cluster my_cluster` | page text and page images for your PDFs, and the document list | 5 PDFs, one CPU job |
| Task generation without a GPU | `nvflow run --all --workflow gdp-pdf:sdg/smoke --cluster my_cluster` | `assign`, `author` with the hosted author, `verify`, `filter`: the full author prompt with skill conditioning, source-checked; no student, so no failure conditioning and no rubric extension | 5 short documents, 3 tasks each, CPU jobs |
| Task generation, full | `nvflow run --all --workflow gdp-pdf:sdg/full --cluster my_cluster` | every stage, with the author and the student served on GPUs: the student is probed first, tasks target what it got wrong, and the rubrics are extended from its graded answers | your documents |
| Task generation, simple recipe | `nvflow run --all --workflow gdp-pdf:sdg/simple --cluster my_cluster` | the base stages with the short author prompt, one writing pass and no script checks | your documents |
| Evaluation | `nvflow run --all --workflow gdp-pdf:eval/smoke --cluster my_cluster` | benchmark download, serving, judge, report | 4 tasks, 2 answers each |
| Evaluation with tools | `nvflow run --all --workflow gdp-pdf:eval/smoke_opencode --cluster my_cluster` | the same as an OpenCode agent in a sandbox | 4 tasks, 1 answer each |
| RL | `nvflow run --all --workflow gdp-pdf:rl/smoke --cluster my_cluster` | 2 updates on generated tasks | see [rl.md](rl.md) |
| RL with tools | `nvflow run --all --workflow gdp-pdf:rl/smoke_opencode --cluster my_cluster` | 2 updates with OpenCode rollouts | see [rl.md](rl.md) |

Before the first one, run the checks that need no cluster:

```bash
uv run nvflow validate --workflow gdp-pdf:eval/smoke
```

```bash
uv run nvflow plan --workflow gdp-pdf:eval/smoke --cluster my_cluster
```

`plan` prints the jobs, GPUs and output paths a run would use and submits nothing. A stage that serves the
author model beside its worker (`sweeps`, `author`, `mine`, `teacher`) is listed without its GPUs: each
of its jobs takes `author_nodes` whole nodes with `author_gpus` GPUs each.

## What a passing run looks like

| Smoke | Passes when |
|---|---|
| Documents | `documents.jsonl` has one row per PDF and `failed.jsonl` is empty |
| Task generation | every stage folder has `completion.json`; `filter` writes its selection, a count of tasks per criterion and `cost.json` |
| Evaluation | `grading/.../scores.md` reports 4 tasks and no missing answer |
| RL | both updates finish and each logs rewards for its rollouts |

## Shared judge smoke on saved tasks

Run from the repository root. Use a target with the GDP.pdf environment in the
`nemo-gym` image, vLLM 0.32.0, the public student weights under `/hf_models`,
and shared storage mounted at `/workspace`. Check these inputs before allocating GPUs.

- Use four or more short tasks with rubrics. By default the workflow reads the first four
  rows of `/workspace/outputs/gdp-pdf/smoke/sdg/verify/tasks.jsonl` from `sdg/smoke`.
  The page text and images must still be accessible under `documents_dir`.
- To use tasks from another run, create `workflows/sdg/private_shared.yaml` in the GDP.pdf
  project with `_base_: profile_shared.yaml`, `verified_tasks`, `documents_dir` and a fresh
  `run_dir`. Use `gdp-pdf:sdg/private_shared` in the commands below.
- The judge is a separate copy of the student checkpoint. This checks routing and rubric
  scoring only. Keep the resulting scores out of benchmark comparisons and task selection.

```bash
uv run nvflow validate --workflow gdp-pdf:sdg/profile_shared
uv run nvflow plan --workflow gdp-pdf:sdg/profile_shared --cluster my_cluster
uv run nvflow run --all --workflow gdp-pdf:sdg/profile_shared --cluster my_cluster
```

Expect one collection job with two policy servers and one judge (4 GPUs each), followed by
a CPU analysis job. Check how the cluster bills partial nodes. Each task gets one answer.
In `<run_dir>/profile/gdp_pdf/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl`,
check for four answers, a nonempty `criterion_evaluations` list covering the rubric of each
answer and no judge failures. A completed job alone can hide masked failures. Check
`grade/completion.json` for four completed answers and zero additional criterion calls.
The same `profile` and `grade` stages run in [both task-generation workflows](sdg.md#shared-profile-judges).

For a control with one judge per chunk, save the following as
`projects/gdp-pdf/workflows/sdg/private_unshared.yaml`. If using custom inputs, inherit
from `private_shared.yaml` instead. Use a different output directory for each comparison.

```yaml
_base_: profile_shared.yaml
run_dir: /workspace/outputs/gdp-pdf/smoke/profile-unshared
student_rollout:
  judge_servers: 2
```

```bash
uv run nvflow plan --workflow gdp-pdf:sdg/private_unshared --cluster my_cluster
uv run nvflow run --all --workflow gdp-pdf:sdg/private_unshared --cluster my_cluster
```

The control requests 16 GPUs across two collection jobs. Compare completed answers,
judge failures, elapsed time and billed GPU-hours. Four rows can establish that both
clients reach the judge. Use a larger sample before drawing throughput conclusions.

## Before you run on a shared cluster

- **CPU jobs and whole nodes.** When the cluster config names a `cpu_partition`, the job launcher asks for a
  whole node for every job it places there. On a busy cluster an 8-CPU job then waits for an empty node. A
  cluster config for CPU-only work that names the CPU partition as `partition` and has no `cpu_partition`
  lets these jobs share nodes.
- **Image roles.** `nvflow plan` does not check that your cluster config names every image role a
  workflow uses. A role missing under `containers` is looked up as a public image of that name when the
  job starts, and the job fails in its first minute. RL needs `nemo-rl`.
- **Job caps.** A queue may cap how many jobs one user has submitted. `nvflow run --all` then stops at
  the first stage over the cap, with the earlier ones queued. Submit the rest by name when those have
  finished: `nvflow run filter --workflow ...`.
- **Requeueing.** Some clusters keep a job requeueable although `--no-requeue` is in `extra_sbatch_args`.
  If yours does and you do not want that, clear the flag after submitting:
  `scontrol update JobId=<id> Requeue=0`.
- **Hosted author.** With `author.runtime: author_api` the author is a hosted model, and its rate limit
  decides the wall time. A document whose calls are still refused after the last retry is reported under
  `errors` in the stage's `completion.json` and gets no task. When too many are refused the stage fails
  and says so in `failure.json`; running the workflow again then tries those documents again and reuses
  the rest.
- **Hosted author and long documents.** The hosted author gets every page image at full resolution, and
  its endpoint caps the request (`max_request_bytes` in `configs/sdg.yaml`, 48 MB). A document over the cap
  is reported under `errors` and gets no task: at 150 DPI that is a document of roughly 65 pages or more.
  Tasks on longer documents need the served author (`sdg/full`, `sdg/simple`).
- **RL: give the smoke long documents.** Two updates on short documents show that the pieces connect, not
  that a full-length prompt fits on the training GPUs. Include tasks whose documents fill the context
  (about 75 pages or more with the default settings).
- **RL: Ray and ports.** The RL job starts a Ray cluster on its nodes with NeMo-Run's template. The run
  below set `ray_template: ray_enroot.sub.j2` in the cluster config and gave Ray's ports through `env_vars`
  (`PORT`, `RAY_CLIENT_SERVER_PORT`, `NODE_MANAGER_PORT`, `OBJECT_MANAGER_PORT`, `RUNTIME_ENV_AGENT_PORT`,
  `DASHBOARD_AGENT_GRPC_PORT`, `DASHBOARD_AGENT_LISTEN_PORT`, `METRICS_EXPORT_PORT`, `MIN_WORKER_PORT`,
  `MAX_WORKER_PORT`), in ranges open between its nodes and clear of the ports `configs/rl/grpo.yaml` uses:
  1400-1999 for the trainer, 3000-4999 for the rollout servers, 5000-5999 for NeMo Gym.
- **RL: disk.** Each save of the 120B model with its optimizer state is about 1.5 TB; the smoke keeps one.
  The first run also writes a converted copy of the start checkpoint under `HF_HOME`.
- **RL: logs.** The Ray start prints the job's environment, the judge key included, into the logs under
  the run's `training/logs`. Keep that folder private.

## Results

Recorded runs. Hardware is what each job asked for, and wall time is the job's, container start
included. The task-generation rows are `sdg/smoke` on ten short documents. Its stages were submitted by
name, in the workflow's order, because the queue caps submitted jobs (see Job caps). The first three RL rows
were run before the workflows' settings moved from environment variables to workflow keys; the last RL row
is the long-document run repeated on the final code. The RL rows used tasks written before task generation became
the two workflows `sdg/full` and `sdg/simple`; the task rows they read have the same fields.

| Smoke | Hardware | Wall time | Result |
|---|---|---|---|
| Documents | 8 CPU cores, 32 GB | 4 min 18 s | 10 of 10 PDFs prepared, 83 pages, none failed |
| Task generation, `sdg/smoke`: `assign` | one CPU job | 1 min 22 s | 10 documents checked, 83 pages, none without text; 10 pairs written, each with sampled skills and a planned length for each request |
| Task generation, `sdg/smoke`: `author`, hosted author | 8 CPU cores, 32 GB | 13 min 31 s | 30 tasks from 10 of 10 documents, all within the size limits, no errors; 15 tasks were kept as first written and 15 after one retry with the script checks' findings; the requests run from 14 to 169 words (median 66), 28 of 30 within a fifth of their planned length; the endpoint refused 13 calls with HTTP 429, which were retried |
| Task generation, `sdg/smoke`: `verify`, hosted checker | 8 CPU cores, 32 GB | 4 min 15 s | 28 of 30 tasks verified against their cited pages, 13 criteria dropped, no errors |
| Task generation, `sdg/smoke`: `filter` | one CPU job | 1 min 32 s | 15 tasks selected of 28; `cost.json` counts 59 hosted calls (the endpoint reports no cost) |
| RL trainer image, checks without a GPU | 4 CPU cores, 16 GB | 7 min | both patches apply, LayerNorm fix active, GDP.pdf environments present, `configs/rl/grpo.yaml` accepted |
| RL, `rl/smoke`: `tasks` | 2 CPU cores, 8 GB | 4 min 59 s | training file of 84 rows from 7 selected tasks of an earlier run of the same documents |
| RL, `rl/smoke`: `train`, short documents | 40 GPUs: 32 train, 8 serve rollouts | 27 min 33 s | both updates finished, 32 graded answers each and none left out; mean reward 0.39 and 0.34; the trainer and the rollout servers agree on the answers' log-probabilities (ratio 1.02); a save after each update |
| RL, `rl/smoke`: `train`, long documents | 40 GPUs: 32 train, 8 serve rollouts | 38 min 8 s | both updates finished on 26 tasks whose 11 documents have 82 to 90 pages; 32 graded answers each and none left out, at about 234,000 and 241,000 tokens per answer; mean reward 0.23 and 0.27; log-probability ratio 1.01 and 1.02; a save after each update |
| RL, `rl/smoke`: `train`, the long-document run a second time | 40 GPUs: 32 train, 8 serve rollouts | 23 min 46 s | resumed from the save: weights, data loader position and the 32 waiting rollouts restored; no update repeated; ended without error |
| RL, `rl/smoke`: `tasks` and `train` on the final code, long documents | 2 CPU cores, 8 GB; then 40 GPUs: 32 train, 8 serve rollouts | 4 min 42 s; 33 min 17 s | training file of 104 rows from the same 26 tasks; both updates finished, 32 graded answers each and none left out, at about 237,000 and 239,000 tokens per answer; mean reward 0.26 and 0.28; log-probability ratio 1.01 and 1.02; a save after each update |
| Task generation, `sdg/full` without failure conditioning: `assign` | one CPU job | 1 min 42 s | 120 documents checked, 3,476 pages; 120 pairs, each with sampled skills and a planned length for each request |
| Task generation, `sdg/full` without failure conditioning: `author`, Kimi K3.1 Pro served on four 4-GPU nodes | 16 GPUs | stopped after 46 min | the server was ready about 12 minutes after the job started; when the job was stopped 42 of 120 documents were finished: 126 tasks, all within the size limits, 26 documents in one writing pass and 16 in two; requests of 45, 66 and 99 words at the quartiles |
| RL, `rl/grpo`: `tasks` | 2 CPU cores, 8 GB | 2 min 42 s | training file of 3,072 rows from 1,024 tasks, every pass shuffled |
| RL, `rl/grpo`: `train`, the full batch of 32 tasks x 8 answers | 40 GPUs: 32 train, 8 serve rollouts | stopped at its first rollouts | no update: one node reached the 600 GB memory limit the job had been given. The smoke's smaller batch fit in it; give the nodes their full memory for the full batch |
| Evaluation, `eval/benchmark`: `generate`, public weights, on documents prepared beforehand | 16 GPUs: 4 servers of 4 | 45 to 60 min per server | 600 of 600 answers collected (100 tasks x 6), none failed; the merge job and `grade` were not run, so there is no score |

The two RL runs, side by side:

| | Short documents | Long documents |
|---|---|---|
| Tokens per answer, prompt included | about 30,000 | about 234,000 and 241,000 |
| Update 1, with the wait for its answers | 6 min 5 s | 16 min 17 s |
| Update 2, with its answers already collected | 2 min | 5 min 42 s |
| Of update 2: training, log-probabilities, save | 26 s, 12 s, 71 s | 169 s, 73 s, 74 s |

The long documents do not fit as they are: the rollout servers refused 48 prompts of 271,000 to 354,000
tokens (51 in the repeated run), the agent shrank the page images and asked again, and every answer was
then graded and trained on. The tasks of the long-document run were written by this pipeline's served author in an earlier run,
because the hosted author cannot take documents of that size.

Not yet run: the stages of task generation after `author` on a served author (`verify` has run with the
hosted author; `profile`, `grade`, the three mine stages and `filter` on their output have not), the probe
stages of failure conditioning, `sdg/simple` on GPUs, the teacher, an RL update at the full batch size, the
merge and `grade` stages of the evaluation, the benchmark download (`eval_data`, which needs a Hugging
Face token), evaluation with tools, RL with tools. Also not run on a cluster on this code: a second run over
a finished run folder (unit tests cover the reuse), and a student stage with no row (it relies on NVFlow's
`allow_empty_input`).
