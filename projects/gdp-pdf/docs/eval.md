# Evaluation

Two workflows score a checkpoint on GDP.pdf. Both give six answers per task, grade every rubric criterion
with a hosted judge, and report the share of answers that pass every criterion and the mean share of
criteria passed (`<run>/grading/.../scores.md` and `scores.json`).

| Workflow | The model gets | Stages |
|---|---|---|
| `eval/benchmark` | page text and page images of the document in the prompt; one turn | `eval_data`, `generate`, `grade` |
| `eval/benchmark_opencode` | the PDF in a sandbox, as an OpenCode agent with shell, Python and image tools | `eval_data`, `generate` |

`eval/smoke` and `eval/smoke_opencode` run 4 tasks to check a cluster; see [smokes.md](smokes.md).

To evaluate your own checkpoint, name it in a file beside the workflow (the repository ignores files
named `private_*`):

```yaml
# projects/gdp-pdf/workflows/eval/private_my_checkpoint.yaml
_base_: benchmark.yaml
eval_model: /workspace/checkpoints/my-checkpoint
run_dir: /workspace/outputs/gdp-pdf/eval/my-checkpoint
```

```bash
uv run nvflow run --all --workflow gdp-pdf:eval/private_my_checkpoint --cluster my_cluster
```

## What you supply

| Item | Where |
|---|---|
| The benchmark | `eval_data` has NeMo Gym download `surgeai/GDP.pdf` from Hugging Face (MIT, for evaluation only). The dataset needs an account with access: list `HF_TOKEN` under `env_vars` in your cluster config, or the download fails with "doesn't exist on the Hub or cannot be accessed". It is never copied into this repository. To evaluate on documents you have already prepared, set `tasks` to their task file and leave `eval_data` out |
| A folder for the benchmark's documents | NeMo Gym writes the PDFs, page text and page images inside its own checkout. Mount a shared folder there in your cluster config: `/shared/gdp-pdf/benchmark:/opt/nemo-gym/resources_servers/gdp_pdf/data` |
| Judge access | The judge is `openai/openai/gpt-5.6-luna` on the NVIDIA inference hub. List `NVIDIA_API_KEY` under `env_vars` in your cluster config; the project ships no key. To use another OpenAI-compatible endpoint, change the `judge` block. |
| Images | The keys below, in your cluster config's `containers`. |

| Image key | Image | Used by |
|---|---|---|
| `nemo-gym` | NVFlow's NeMo Gym image (Gym `12dc756`), rebuilt with the GDP.pdf environment | `eval/benchmark` |
| `nemo-gym` | for `eval/benchmark_opencode`: NeMo Gym built from its `main` branch at `9e2e5d0a` or newer, under the same key in the cluster config you run that workflow with | `eval/benchmark_opencode` |
| `vllm` | `vllm/vllm-openai`, v0.32.0 or newer | serving Nemotron 3.5 Super VL |

vLLM before 0.32.0 serves the model without its final vision LayerNorm and reports no error, so scores from
an older server are not comparable.

## Sandbox isolation

In `eval/benchmark_opencode` the model runs shell commands. Build the sandbox image from NeMo Gym's
`resources_servers/gdp_pdf/Dockerfile` (it holds OpenCode 1.17.11 and the document tools) and name it
as the workflow's `sandbox_image`. Each session runs in an Apptainer container that sees none of the host's files
or environment. NeMo Gym does not cut an Apptainer sandbox off from the network, so the workflow sets
`allow_unisolated_sandbox: true`: run it only on nodes without access to anything the model must not reach.

## Settings

| Setting | `eval/benchmark` | `eval/benchmark_opencode` |
|---|---|---|
| Answers per task | 6 | 6 |
| Sampling | temperature 0.6, top-p 1.0 | temperature 0.6, top-p 1.0 |
| Output tokens | 131,072 per answer | 32,768 per model call |
| Context | 400,000 tokens | 131,072 tokens |
| Agent steps | 1 | 40 |
| Page images | 150 DPI, shrunk when the prompt does not fit | rendered by the agent |
| Judge | medium reasoning effort, one call per criterion | the same |
