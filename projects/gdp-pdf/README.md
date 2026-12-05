# GDP.pdf: task generation and post-training for long-document question answering

This project generates training tasks for a model that answers professional requests about long PDFs, the
setting of the [GDP.pdf benchmark](https://huggingface.co/datasets/surgeai/GDP.pdf). A task is a request about
one document plus a rubric of criteria that an answer is graded against.

There are two workflows:

| Workflow | What it runs |
|---|---|
| `sdg/full` | the full pipeline: the author writes requests and rubrics for each document, every criterion is checked against the pages it cites, the student answers every task, and a filter keeps the tasks the student does not always solve. Three additions sit on top, each with its own switch |
| `sdg/simple` | the simple recipe: a short author prompt (requests and rubrics, without the advice on requests, rubric size and wording), one writing pass, no script checks, and none of the three additions |

The three additions of `sdg/full`, all on by default:

| Switch | What it adds | Stages it adds |
|---|---|---|
| `skill_conditioning` | the author is told which skills each task should stress, sampled by how often the student fails each | none |
| `failure_conditioning` | the student is probed with sweep questions on every document first, and the author is told what it got wrong on this one | `sweeps`, `confirm`, `probe`, `score` |
| `rubric_extension` | criteria are written from what the student's graded answers got wrong, source-checked, and added to the rubric | `mine`, `mine_verify`, `mine_grade` |

Each can be turned off on its own ([docs/sdg.md](docs/sdg.md), "Switches"). Everything else is the same
whatever the switches: the documents, the user (a role and a voice), each task's planned request length
and rubric size, the rubric rules, the script checks, the source check, the student's answers, and the task
criteria that decide which tasks are kept.

`data/sdg/` holds what the author is given besides the document. Profile cards name a role for a kind of
document (who is asking). Requester cards are short notes on how a request is written (the voice). What the
user asks for is left to the author. Rubric shapes give the size of a rubric: the number of criteria and how
many are implicit and avoid.
The skill list names what answers are graded on, with a sampling weight per skill; replace the weights with
your own student's. The project ships no PDFs: you bring your own documents.

## The steps

| Step | Workflow | What it does | Guide |
|---|---|---|---|
| 1. Documents | `documents/prepare` | page text and page images for your PDFs, and the document list | [docs/sdg.md](docs/sdg.md) |
| 2. Task generation | `sdg/full`, `sdg/simple` | tasks, source-checked and filtered by the student's answers, with optional teacher answers | [docs/sdg.md](docs/sdg.md) |
| 3. RL | `rl/grpo`, `rl/grpo_opencode` | GRPO on generated tasks, rewarded by the rubric | [docs/rl.md](docs/rl.md) |
| 4. Evaluation | `eval/benchmark`, `eval/benchmark_opencode` | GDP.pdf scores of a checkpoint | [docs/eval.md](docs/eval.md) |

Every step is started the same way, and nothing keeps running on the machine you submit from:

```bash
uv run nvflow run --all --workflow gdp-pdf:sdg/full --cluster my_cluster
```

A workflow named `_opencode` is the with-tools form of the one beside it: the model works as an OpenCode
agent in a sandbox that holds the PDF, instead of getting the document in its prompt. Each step has a
short `smoke` next to it; [docs/smokes.md](docs/smokes.md) lists them. A run's own paths go in a
`private_<name>.yaml` file beside the workflow, with `_base_` naming the workflow it changes
([docs/sdg.md](docs/sdg.md) shows one).

Supervised fine-tuning on the teacher's answers is not in this project yet. The optional `teacher` stage
of task generation writes the answers such a step trains on.

## What you supply

| Item | Notes |
|---|---|
| PDFs | none are shipped; list yours for `documents/prepare` |
| Model weights | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (student) and `moonshotai/Kimi-K3.1-Pro` (author and teacher), from Hugging Face |
| Endpoint key | the checker and the judge are hosted models; set `NVIDIA_API_KEY` in your cluster config, or point the roles at another OpenAI-compatible endpoint |
| Images | NVFlow's worker images under their standard names (`nemo-skills`, `nemo-gym`, `vllm`, `nemo-rl`); the student needs vLLM 0.32.0 or newer. For RL, `nemo-rl` must be the trainer image built from `dockerfiles/Dockerfile.nemo-rl` (public NeMo-RL 0.8.0 plus two patches of this project). Each guide names its images. |

## Layout

| Path | Contents |
|---|---|
| `workflows/` | one folder per step: `documents`, `sdg`, `rl`, `eval` |
| `configs/` | `sdg.yaml`: every threshold and model of task generation, by name; training configs |
| `prompts/sdg/` | the two author prompts (full and simple), the skill block and the failure text that fill the full prompt's slot, the probe, mining, source-check and judge prompts |
| `data/sdg/` | profile cards (roles), requester cards (voices), the skill list and rubric shapes |
| `nvgdp_pdf/` | `sdg/` (the workers of task generation), `documents.py`, `eval_report.py`, `rl_tasks.py` (the training file for RL), `stages.py` (NVFlow stages that run one worker or one trainer as a job) |
| `dockerfiles/`, `patches/` | the RL trainer image: public NeMo-RL 0.8.0 with two patches |
| `docs/` | one guide per step, and the smokes |
| `tests/` | unit tests; no network, no GPU |

## Check the project locally

From the NVFlow checkout, after the contributor setup in the top-level README:

```bash
uv run nvflow list-workflows --project gdp-pdf
```

```bash
uv run nvflow validate --workflow gdp-pdf:sdg/full
```

```bash
PYTHONPATH=projects/gdp-pdf uv run pytest projects/gdp-pdf/tests --no-cov
```

None of these commands submits a job or calls a model.
