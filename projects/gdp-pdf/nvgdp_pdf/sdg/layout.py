# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Where each stage of a task-generation run reads and writes.

One run folder holds one run. The workflows (workflows/sdg/full.yaml, simple.yaml) give
every stage the same few arguments; this module turns them into the stage's config, so a stage finds the
stages before it by its place in the folder and no file has to be passed from one job to the next:

    <run_dir>/pairs.jsonl                 assign: one row per document, with its cards and conditioning
    <run_dir>/assign/                     the document check and the assignment's counts
    <run_dir>/author/shard-<i>/           drafts.jsonl
    <run_dir>/verify/                     tasks.jsonl (source-checked), all-tasks.jsonl (every draft)
    <run_dir>/profile/                    the student's answers (a NeMo Gym collection)
    <run_dir>/grade/grading/grades.jsonl  the judge's grades of those answers
    <run_dir>/mine/shard-<i>/, mine_verify/, mine_grade/   rubric extension: criteria written from the
                                          graded answers
    <run_dir>/teacher/                    optional teacher answers
    <run_dir>/filter/                     selected-tasks.jsonl, yield.json, cost.json
    failure conditioning, before assign:
    <run_dir>/sweeps/shard-<i>/, confirm/, probe/ (a NeMo Gym collection), score/hard-spots.jsonl
    <probe_dir>/                          the probe's results per document, reusable by a later run
"""

from types import SimpleNamespace

from . import pipeline

RUN_KEYS = (
    "conditioning",
    "rubric_extension",
    "run_dir",
    "documents",
    "student_model",
    "profile_judge",
    "author_model",
    "probe_dir",
    "settings",
)

# Inside a NeMo Gym collection's output folder (environment gdp_pdf): the answers of every chunk, merged
# by the collection's last job.
ROLLOUTS = "gdp_pdf/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl"
CARDS = {
    "profiles": "data/sdg/profile-cards.json",
    "styles": "data/sdg/requester-cards.json",
    "catalog": "data/sdg/skills.json",
}
SHARDED = (
    "sweeps",
    "author",
    "mine",
)  # stages that run beside the author model's server, one job per shard
PROBE = ("sweeps", "confirm", "score")
MINING = ("mine", "mine_verify", "mine_grade")


def stage_dir(run_dir, operation, shard=0):
    folder = f"{str(run_dir).rstrip('/')}/{operation}"
    return f"{folder}/shard-{shard}" if operation in SHARDED else folder


def shards_of(run_dir, operation, filename):
    """A pattern for one file of every shard of a sharded stage."""
    return f"{str(run_dir).rstrip('/')}/{operation}/shard-*/{filename}"


def stage_config(operation, run, shard=0, shards=1):
    """The config of one operation of a run. `run` is the workflow's `run` mapping: run_dir, documents,
    student_model, the switches `conditioning` ({skills, failures}; both off when not given) and
    `rubric_extension` (off when not given), and optionally author_model (the checkpoint served as the
    author), probe_dir and settings (overrides of configs/sdg.yaml)."""
    a = SimpleNamespace(
        operation=operation,
        shard=shard,
        shards=shards,
        **{name: run.get(name) for name in RUN_KEYS},
    )
    unknown = sorted(set(run) - set(RUN_KEYS))
    if unknown or not a.run_dir:
        raise ValueError(f"run needs run_dir; unknown keys: {unknown}")
    if a.rubric_extension not in (None, True, False):
        raise ValueError(f"rubric_extension is true or false; got {a.rubric_extension}")
    conditioning = {name: bool((a.conditioning or {}).get(name)) for name in pipeline.CONDITIONS}
    name = pipeline.conditioned_on(a.conditioning)
    settings = pipeline.settings(a.settings)
    root = str(a.run_dir).rstrip("/")
    prompts = str(pipeline.PROMPTS)
    base = {
        "operation": a.operation,
        "conditioning": conditioning,
        "conditioned_on": name,
        "settings": settings,
        "runtimes": settings["models"]["runtimes"],
        "sampling": settings["models"]["sampling"],
        "prompts": prompts,
        "prompts_dir": prompts,
        "cache_dir": root + "/cache",
        "output_dir": stage_dir(root, a.operation, a.shard),
    }
    pairs = root + "/pairs.jsonl"
    answers = f"{root}/profile/{ROLLOUTS}"
    grades = f"{root}/grade/grading/grades.jsonl"
    # The checkpoint the job serves under the author's name: the cached sweeps and mined criteria depend on it.
    author = {"author_model": a.author_model} if a.author_model else {}
    if a.operation == "assign":
        return {
            **base,
            "documents": a.documents,
            "pairs": pairs,
            "hard_spots": f"{root}/score/hard-spots.jsonl",
            **{name: str(pipeline.PROJECT / path) for name, path in CARDS.items()},
        }
    if a.operation in PROBE:
        if not conditioning["failures"]:
            raise ValueError(
                "The student is probed only with failure conditioning: turn conditioning.failures on, "
                "or take the probe stages out of pipeline_stages"
            )
        probe = {
            **base,
            **author,
            "probe_dir": a.probe_dir or root + "/probe-cache",
            "documents": a.documents,
            "student_model": a.student_model,
        }
        if a.operation == "sweeps":
            return {**probe, "shard": [a.shard, a.shards]}
        if a.operation == "confirm":
            return probe
        return {**probe, "rollouts": f"{root}/probe/{ROLLOUTS}"}
    if a.operation == "author":
        return {**base, "inputs": pairs, "shard": [a.shard, a.shards]}
    if a.operation == "verify":
        return {
            **base,
            "inputs": pairs,
            "drafts": shards_of(root, "author", "drafts.jsonl"),
            "source_prompt": f"{prompts}/{settings['verify']['prompt']}",
        }
    if a.operation in MINING and not a.rubric_extension:
        raise ValueError(
            "The mine stages run only with rubric extension: turn rubric_extension on, or take them "
            "out of pipeline_stages"
        )
    if a.operation == "mine":
        return {
            **base,
            **author,
            "tasks": f"{root}/verify/tasks.jsonl",
            "grades": grades,
            "shard": [a.shard, a.shards],
        }
    if a.operation == "mine_verify":
        # The verify operation on the mine stage's candidates: task rows that hold only the new criteria, one
        # to four each, so a single supported criterion keeps the row.
        checking = {**settings, "verify": {**settings["verify"], "min_supported_criteria": 1}}
        return {
            **base,
            "operation": "verify",
            "settings": checking,
            "inputs": pairs,
            "drafts": shards_of(root, "mine", "candidates.jsonl"),
            "source_prompt": f"{prompts}/{settings['verify']['prompt']}",
        }
    if a.operation == "mine_grade":
        if a.profile_judge:
            # Start a fresh copy beside this worker. The shared profile servers have exited.
            base["runtimes"] = {
                **base["runtimes"],
                "judge": {
                    "api_base": "http://$SLURM_MASTER_NODE:5000/v1",
                    "model": a.profile_judge,
                    "timeout_seconds": 900,
                    "transport_attempts": 3,
                },
            }
            base["sampling"] = {
                **base["sampling"],
                "judge": {
                    "max_completion_tokens": 4096,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            }
            base["grade_concurrency"] = 8
        return {
            **base,
            "judge_prompts": prompts + "/judge",
            "all_tasks": f"{root}/verify/all-tasks.jsonl",
            "mined": shards_of(root, "mine", "mined.jsonl"),
            "checked": f"{root}/mine_verify/tasks.jsonl",
            "rollouts": answers,
            "grades": grades,
        }
    if a.operation == "teacher":
        # The teacher (teacher.AdaptiveTeacher): first answer at or above the minimum score, at most
        # max_attempts independent answers, each graded as it finishes.
        return {
            "operation": "teacher",
            "output_dir": base["output_dir"],
            "runtime": settings["models"]["runtimes"]["teacher"],
            "sampling": settings["models"]["sampling"]["teacher"],
            "grade": {
                "runtime": settings["models"]["runtimes"]["judge"],
                "sampling": settings["models"]["sampling"]["judge"],
                "prompts": prompts + "/judge",
                "protocol": settings["judge"]["protocol"],
                "concurrency": 128,
            },
            "max_attempts": settings["teacher"]["max_attempts"],
            "minimum_score": settings["teacher"]["minimum_score"],
            "tasks": f"{root}/verify/tasks.jsonl",
        }
    if a.operation == "grade":
        return {
            **base,
            "judge_prompts": prompts + "/judge",
            "rollouts": answers,
            "profile_judge": a.profile_judge,
        }
    if a.operation == "filter":
        # With rubric extension the filter reads the mine stages' output: the same tasks with the mined
        # criteria appended, and the student's grades on the extended rubrics. It needs mine_grade's
        # completion file: a mine_grade job that is running or failed has written files and no completion.
        mined = bool(a.rubric_extension)
        return {
            **base,
            "run_dir": root,
            **({"needs": f"{root}/mine_grade/completion.json"} if mined else {}),
            "tasks": f"{root}/mine_grade/all-tasks.jsonl"
            if mined
            else f"{root}/verify/all-tasks.jsonl",
            "teacher": f"{root}/teacher/selection.jsonl",
            "student": f"{root}/mine_grade/grades.jsonl" if mined else grades,
        }
    raise ValueError(f"Unknown operation: {a.operation}")
