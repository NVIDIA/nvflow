# Task generation

Task generation is one of two NVFlow workflows. One command submits all of its stages, each waiting for the
one before it:

```bash
uv run nvflow run --all --workflow gdp-pdf:sdg/full --cluster my_cluster
```

```bash
uv run nvflow run --all --workflow gdp-pdf:sdg/simple --cluster my_cluster
```

| Workflow | What it runs |
|---|---|
| `sdg/full` | the full pipeline, with its three additions on: skill conditioning, failure conditioning and rubric extension |
| `sdg/simple` | the simple recipe: the short author prompt `generate-simple.yaml`, one writing pass, no script checks, none of the three additions |

Nothing keeps running on the machine you submit from. `nvflow status` shows the jobs; the results stay on
the cluster, under the run folder.

## Stages

| Stage | Model | Reads → writes (under the run folder) |
|---|---|---|
| `sweeps` (failure conditioning) | author | pages → sweep questions with their parts, per document |
| `confirm` (failure conditioning) | none by default | sweeps → `confirm/rows.jsonl`, the student's probe rows |
| `probe` (failure conditioning) | student | probe rows → the student's answers |
| `score` (failure conditioning) | judge | answers → `score/hard-spots.jsonl`: the parts the student missed |
| `assign` | none | document list, cards, hard spots → `pairs.jsonl` (each document's user, request lengths, rubric plans and what fills the author prompt's slot), `assign/documents-checked.jsonl` |
| `author` | author | pairs and pages → `author/shard-*/drafts.jsonl`; rubrics that fail the script checks go back to the author |
| `verify` | checker | drafts and cited pages → `verify/tasks.jsonl` (verified), `verify/all-tasks.jsonl` |
| `profile` | student, shared local judge | verified tasks → answers with per-criterion verdicts |
| `grade` | none | inline verdicts → `grade/grading/grades.jsonl` |
| `mine`, `mine_verify`, `mine_grade` (rubric extension) | author, checker, judge | graded answers → criteria on what the answers got wrong, appended to the rubric |
| `filter` | none | tasks and grades → `filter/decisions.jsonl`, `selected-tasks.jsonl`, `yield.json`, `cost.json` |
| `teacher` (optional) | teacher, judge | verified tasks → `teacher/selection.jsonl` |

The stages are ordinary NVFlow stages of [workflows/sdg/full.yaml](../workflows/sdg/full.yaml).
[simple.yaml](../workflows/sdg/simple.yaml) inherits them, turns the three switches off, leaves their
stages out and swaps the author prompt for the short one. The
author, checker and judge steps run one project worker per job (`nvgdp_pdf.sdg.worker`), which finds the
stages before it by their place in the run folder
([nvgdp_pdf/sdg/layout.py](../nvgdp_pdf/sdg/layout.py)). The student stages (`probe`, `profile`) are
NVFlow's `nemo_gym.collect`: the student on one node, the document as page text and page images, the
sampling of RL rollouts. The probe collects ungraded answers for the hosted part-by-part scorer.

## Shared profile judges

Both `sdg/simple` and `sdg/full` start two policy servers sharing one local rubric judge in
`profile`. Each server uses four GPUs, so the collection requests 12 GPUs. Each task still gets
four answers. The judge runs a separate copy of the student checkpoint by default. Its scores
can change the selection and the mined criteria relative to the hosted judge. Compare the
verdicts on a small sample before using the selection for training.

Try [the saved-task smoke](smokes.md#shared-judge-smoke-on-saved-tasks) first. Use a fresh
`run_dir` for each experiment to keep saved grades, criteria and stage completions separate.
For example, save the following as `projects/gdp-pdf/workflows/sdg/private_shared_full.yaml`
and substitute `simple.yaml` for the short recipe.

```yaml
_base_: full.yaml
run_dir: /workspace/outputs/gdp-pdf/sdg/shared-full-k4-n2
student_rollout:
  num_chunks: 4
  judge_servers: 2
```

```bash
uv run nvflow plan --workflow gdp-pdf:sdg/private_shared_full --cluster my_cluster
uv run nvflow run --all --workflow gdp-pdf:sdg/private_shared_full --cluster my_cluster
```

This example requests two collection jobs with two policy servers and one judge each (24 GPUs
in total). `num_chunks` sets the number of policy servers. `judge_servers` sets the number of
local judges. To change answers per task, set both `student_rollout.num_repeats` and
`settings.student.answers`. The separate `probe_rollout` has no shared judge.

The CPU `grade` worker imports the original `criterion_evaluations` without another judge
call. Masked attempts and invalid verdicts have status `grading_incomplete` and no reward.
Inspect `grade/completion.json` or `grade/failure.json` and `grade/grading/errors.json`.
A truncated answer keeps the existing incomplete-answer policy described below.

In `full`, `mine_grade` starts a new copy of the local judge on four GPUs after the profile
servers exit. It grades only the newly supported criteria on previously graded answers.
Set `gpu_partition` for served workers if your target has a CPU partition. The static plan
shows these workers as CPU tasks even when they start a GPU server. The hosted source
checker, probe scorer and optional teacher grader still need the configured endpoint key.

`filter` writes what the run's hosted calls cost, per stage and per kept task, to `cost.json`. GPU time is
in your scheduler's accounting of the run's jobs.

The task criteria of the `filter` stage, with their settings in `configs/sdg.yaml`:

| Criterion | Passes when |
|---|---|
| `verified` | the source check supported at least `verify.min_supported_criteria` criteria on their cited pages |
| `sized` | the rubric, as it stands after the source check, passes the script checks (`validator.*`) |
| `teacher_solves` | one of the teacher's first `teacher.max_attempts` answers reaches `teacher.minimum_score` |
| `student_not_always` | at least `criteria.student_min_failing_answers` of the student's answers miss a criterion |
| `student_varies` | the student's answers differ in reward (`criteria.reward_spread`) |

`criteria.enabled` lists the criteria that decide. `teacher_solves` is off by default; add it, and the
`teacher` stage, when selecting tasks a teacher can solve.

To base difficulty on graded answers alone, set `settings.student.min_graded_answers` in your
workflow. For example, set it to 2 with four attempts per task. The filter then uses all graded
answers, including genuine zero scores. With fewer than two grades, both student criteria lack
evidence. Ungraded attempts get `null` in `decisions.jsonl`, so easiest-first training ignores
them too. The default of `null` keeps the existing policy of scoring incomplete answers as zero.
You can rerun just `filter` on the saved grades to compare selections.

## Switches

The three additions of `sdg/full` are keys at the top of the workflow file, each `true` there:

| Switch | On | Off |
|---|---|---|
| `skill_conditioning` | the author prompt's slot holds the skills each task should stress, drawn from `data/sdg/skills.json` by weight | the slot holds no skills |
| `failure_conditioning` | the four probe stages run first, and the slot holds what the student got wrong on this document. A document where it missed nothing gets no task | no probe; every document gets tasks |
| `rubric_extension` | the three mine stages add criteria on what the student's graded answers got wrong, and the filter reads the extended rubrics | the rubric stays as the source check left it |

Any combination works. With both conditioning switches off the slot is empty and the author sees only the
document, the user and the plans.

Turn a switch off in your private workflow file (next section). `skill_conditioning` is one line. A stage
list is fixed text, so the two additions that have stages of their own take the stage list and one
dependency as well. Without failure conditioning:

```yaml
_base_: full.yaml
failure_conditioning: false
pipeline_stages: [assign, author, verify, profile, grade, mine, mine_verify, mine_grade, filter]
stages:
  assign: {dependencies: []}
```

Without rubric extension:

```yaml
_base_: full.yaml
rubric_extension: false
pipeline_stages: [sweeps, confirm, probe, score, assign, author, verify, profile, grade, filter]
stages:
  filter: {dependencies: [grade]}
```

With all three off, and the full author prompt kept:

```yaml
_base_: full.yaml
skill_conditioning: false
failure_conditioning: false
rubric_extension: false
pipeline_stages: [assign, author, verify, profile, grade, filter]
stages:
  assign: {dependencies: []}
  filter: {dependencies: [grade]}
```

A switch and the stage list that do not agree stop the run with a message that names the switch: a probe or
mine stage refuses to run with its switch off, `assign` refuses to run with failure conditioning on and no
probe result, and `filter` refuses to run with rubric extension on before `mine_grade` has finished.

## Documents

You supply the documents. The pipeline reads a document list, one JSON object per line:

| Field | Meaning |
|---|---|
| `sha256` | the PDF's SHA-256 |
| `domain` | one of the domains of the profile and requester cards in `data/sdg/` |
| `document_type` | a `document_type` of `data/sdg/profile-cards.json`, matched exactly, to draw a role written for it; any other value draws a role from the whole domain |
| `pdf` | path of the PDF |
| `document_manifest` | path of a JSON manifest with `pages`: one entry per page with `page_number`, `text` and `image` |
| `pages` | number of pages |

The manifest is the format NeMo Gym's GDP.pdf benchmark code writes when it prepares a document (page text
from LiteParse with OCR, page images at 150 DPI). The pipeline never opens the PDF itself.

`workflows/documents/prepare.yaml` writes the manifests and this list from your PDFs. List them in a JSONL
file, one object per PDF with `pdf`, `domain` and `document_type`, name that file as `pdf_list`, then:

```bash
uv run nvflow run --all --workflow gdp-pdf:documents/prepare --cluster my_cluster
```

The list is `documents.jsonl` in the workflow's `output_dir`; PDFs that could not be read are in
`failed.jsonl`. Task generation reads that folder as `documents_dir`.

## Your own paths and settings

Every value of a run is a key at the top of the workflow file: the three switches, `run_dir`,
`documents_dir`, `student_model`, `author_model`, the author server's layout (`author_gpus`, `author_nodes`, `author_tensor_parallel`,
`author_pipeline_parallel`, `author_context`), `shards` and `settings`. To change them, write a file named
`private_<name>.yaml` beside the workflow. The repository ignores files with that prefix, so they do not
block a submission and are not published:

```yaml
# projects/gdp-pdf/workflows/sdg/private_my_run.yaml
_base_: full.yaml
run_dir: /workspace/outputs/gdp-pdf/sdg/my-run
documents_dir: /workspace/outputs/gdp-pdf/my-documents
shards: 4
settings:
  assign:
    tasks_per_document: 2
```

```bash
uv run nvflow run --all --workflow gdp-pdf:sdg/private_my_run --cluster my_cluster
```

`settings` overrides `configs/sdg.yaml` by name: every threshold and model of task generation is there.
Commit your changes to tracked files before launching: jobs see committed files only.

To add the teacher, put `teacher` before `filter` in `pipeline_stages`, add it to the filter's
dependencies and add `teacher_solves` to `criteria.enabled`. The teacher answers the task as the source
check left it: its answers are not graded on the criteria rubric extension adds afterwards.

`assign.request_words` in `configs/sdg.yaml` plans each request's length in words (a log-normal draw around
a median), and `assign.shapes` plans each rubric's size. Remove either to leave that choice to the author;
without a planned length the author writes longer requests and few short ones.

`shards` is the number of jobs of each author-model stage. A run folder keeps the number it was
started with; a stage refuses a folder written with another one.

## Rerunning

Run the same command again. Every stage is submitted again, and (a finished stage that serves the
author model still starts its server first; to avoid that, name the stages from the failed one on
instead of `--all`):

- A stage that finished (its folder has `completion.json`) is not run again, so the files later stages
  have read stay as they are. This includes a stage that finished with a few documents or tasks under
  `errors`: they stay left out.
- A stage that failed or was cut off runs again and reuses its finished documents and tasks and every
  saved model answer. A call that was refused or dropped, or whose job ended first, is sent again; an
  answer that came back unusable is not requested twice. A stage with too many errors (more than 3
  and more than a tenth of its documents, tasks or answers, or all of them) fails and leaves its counts
  in `failure.json`.
- `filter` is computed again every time, so a changed `criteria` or `selection` setting takes effect.

To redo a finished stage, remove its folder and the folders of the stages after it, or start a new run
folder. Settings of the earlier stages, the document list and `shards` belong to the run folder: change
them in a new one.

To run one stage alone, name it in place of `--all`. It starts at once and waits for no other stage:

```bash
uv run nvflow run filter --workflow gdp-pdf:sdg/full --cluster my_cluster
```

With failure conditioning the probe's results are kept per document under `probe_dir` (default: inside the run
folder). Point a later run at the same folder and it skips the documents that are done. A folder made with
other prompts, limits, author model or student checkpoint is refused.

## Models

Models are named by role in `configs/sdg.yaml` under `models.runtimes`:

| Role | Used by | Default |
|---|---|---|
| `author`, `teacher` | sweeps, author, mine, teacher | Kimi K3.1 Pro on a vLLM server on the job's own GPUs (`author_model`, default `moonshotai/Kimi-K3.1-Pro`) |
| `author_api` | author, as an alternative | `nvidia/moonshotai/kimi-k3.1-pro`, hosted |
| `checker` | verify, mine_verify | `azure/openai/gpt-6.1-sol`, hosted |
| `local_judge` (workflow) | profile, mine_grade | a separate copy of `student_model` |
| `judge`, `judge_parts` | teacher, score | `openai/openai/gpt-5.6-luna`, hosted |

The hosted roles call the NVIDIA inference hub with these model names, the ones the pipeline was developed
with. The project ships no key: you supply the endpoint access. Each hosted role is three values, `api_base`,
`model`, and `api_key_name` (the name of the environment variable that holds the key, `NVIDIA_API_KEY` by
default). To use another OpenAI-compatible endpoint, override the three values through the workflow's
`settings`. The jobs need the key in their environment: list the variable's bare name under `env_vars` in
your cluster config, as the NVFlow guide to [hosted model endpoints](../../../docs/hosted-endpoints.md)
describes.

With `settings: {author: {runtime: author_api}}` the author is the hosted model. The `author` stage
then needs no server: also set its `uses` to `project:nvgdp_pdf.stages:WorkerStage`, as
[workflows/sdg/smoke.yaml](../workflows/sdg/smoke.yaml) does, or the job still takes a GPU node and
serves the author model beside the worker.

## Images

| Role in the cluster config | Used by | Needs |
|---|---|---|
| `nemo-skills` | the CPU stages | NVFlow's worker image |
| `nemo-gym` | `profile`, `probe`, `teacher`, `documents/prepare` | NVFlow's NeMo Gym image, which installs the GDP.pdf environment; rebuild an image built before this project was added |
| `vllm` | the author, student and local judge servers | NVFlow now pins vLLM 0.32.0. Older releases drop the student checkpoint's final vision LayerNorm without an error. |

Kimi K3.1 Pro needs vLLM's build for it (`vllm/vllm-openai:kimi-k31`). When that is not the image your
cluster config names `vllm`, set `author_image` in your workflow file to its image path; the student keeps `vllm`.

The author is about 1.5 TB of weights and is served on 16 GPUs with a 524,288-token context: two 8-GPU nodes
by default (tensor parallel 8 x pipeline parallel 2), or four 4-GPU nodes (`author_gpus: 4`,
`author_nodes: 4`, `author_tensor_parallel: 16`, `author_pipeline_parallel: 1`). A server on more than one
node is started through Ray, so the author image must have Ray installed; the public `kimi-k31` image does
not, so add it (`pip install ray`) when you build yours. The reported runs also set these variables for the
server, through `env_vars` of the cluster config: `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_USE_RUST_FRONTEND=0`,
`VLLM_ALLREDUCE_USE_FLASHINFER=1`, `VLLM_ENGINE_READY_TIMEOUT_S=3600`, `NCCL_CUMEM_ENABLE=1`.
