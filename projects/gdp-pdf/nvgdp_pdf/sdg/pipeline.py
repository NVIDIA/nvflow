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

"""Synthetic task generation for long PDFs: one author prompt with a single conditioning slot.

The slot holds what the author is told about the student. Two switches fill it, each on its own:
  skills    the skills each task should stress, sampled by how often the student fails each;
  failures  what the student got wrong on this document when it was probed with sweep questions
            (student_probe).
With both off the slot is empty. A third switch, `rubric_extension`, adds criteria written from the student's
graded answers after the tasks are written (mining).

This module holds the settings and the prompt rendering. Stages: inputs (documents, the user draw and the
slot's value), student_probe (sweeps and hard spots for failure conditioning), validator (rubric script checks),
worker (author, source check, grading), mining (criteria written from the student's graded answers),
task_filter (task criteria and the selection), layout (where each stage reads and writes).
"""

import copy
import json
import math
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
PROMPTS = PROJECT / "prompts/sdg"
CONDITIONS = ("skills", "failures")
SLOT = "{conditioning}\n\n"


def settings(overrides=None, path=None):
    """configs/sdg.yaml with nested overrides applied; every threshold of the pipeline has a name there."""
    values = yaml.safe_load(Path(path or PROJECT / "configs/sdg.yaml").read_text())

    def merge(base, extra):
        for key, value in (extra or {}).items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merge(base[key], value)
            else:
                base[key] = copy.deepcopy(value)
        return base

    return merge(values, overrides)


def conditioned_on(conditioning):
    """The name of what the author is told about the student: none, skills, failures or skills-failures.
    `conditioning` is the run's two switches, {"skills": true or false, "failures": true or false}."""
    conditioning = conditioning or {}
    unknown = sorted(set(conditioning) - set(CONDITIONS))
    if unknown or any(type(value) is not bool for value in conditioning.values()):
        raise ValueError(
            f"conditioning takes skills and failures, each true or false; got {conditioning}"
        )
    return "-".join(name for name in CONDITIONS if conditioning.get(name)) or "none"


def prompt_files(settings):
    """The prompt files of a run (`prompts` in configs/sdg.yaml): the author prompt, the skill block and the
    skill file."""
    return settings["prompts"]


def failure_lines(spots):
    """The document's hard spots as prose: one line per sweep (its kind of work, pages and question), then one
    line per part the student missed, with the correct content, what the student said and how often it was wrong.

    `spots` is already cut to what the author is shown (inputs.load_hard_spots). Skills appear by name.
    """
    names = {skill["id"]: skill["name"] for skill in skills()}
    lines = []
    for spot in spots:
        image = ", needs the page image" if spot.get("needs_image") else ""
        pages = ", ".join(str(page) for page in (spot.get("pages") or [])[:6])
        lines.append(
            f'Sweep ({names.get(spot["skill"], spot["skill"])}{image}; pages {pages}): "{spot["question"]}"'
        )
        for part in spot["parts"]:
            how = "sometimes" if part["wrong_tries"] < part["tries"] else "always"
            said = (
                f'; the assistant said "{part["said"][0]}"'
                if part["said"]
                else "; the assistant left it out"
            )
            lines.append(
                f"  - {part['item']}: correct is {part['right']}{said} "
                f"({how}: wrong in {part['wrong_tries']} of {part['tries']} tries)"
            )
    return "\n".join(lines)


def skill_lines(modes, listed=()):
    """The sampled failure categories as prose: each task's category names, then each description once.

    The ids of the catalog stay in the stored record (pairs.jsonl) and never reach the author. `listed` is the
    skill file. When it says what a criterion on each sampled skill looks like, every skill is described in
    full from the file, in the file's order (describe); otherwise by its stored description.
    """
    by_id = {definition["id"]: definition for definition in modes["definitions"]}
    if len({definition["name"] for definition in by_id.values()}) != len(by_id):
        raise ValueError("Failure categories need distinct names: the author sees names, not ids")
    tasks = [
        f"- Task {number}: " + "; ".join(by_id[mode]["name"] for mode in ids) + "."
        for number, ids in enumerate(modes["per_task"], 1)
    ]
    full = [skill for skill in listed if skill["id"] in by_id and "criterion" in skill]
    if len(full) == len(by_id):
        descriptions = [describe(skill) for skill in full]
    else:
        descriptions = [
            f"{definition['name']}: {definition['description']}"
            for definition in modes["definitions"]
        ]
    return "\n".join(tasks) + "\n\n" + "\n".join(descriptions)


def describe(skill):
    """One skill of the skill file for the author: what it is, how the assistant fails at it, when a task stresses it,
    what a criterion on it looks like and what does not count."""
    return (
        f"{skill['name']}.\n  What it is: {skill['demand']}\n  How the assistant fails: {skill['failure']}\n"
        f"  A task stresses it when {lower(skill['task'])}\n  A criterion on it: {skill['criterion']}\n"
        f"  Does not count: {skill['not_counted']}"
    )


def lower(text):
    return text[0].lower() + text[1:]


SKILLS = PROJECT / "data/sdg/skills.json"


def skills(path=SKILLS):
    """The fixed skill list: the one file skill conditioning, the probe and the mined criteria all read."""
    return json.loads(Path(path).read_text())["skills"]


def skill_catalog(path=SKILLS):
    """The skill list as the catalog skill conditioning samples from: weight = how often the student
    fails at it, and a description for the author (how a weaker model fails, and what a task needs to stress it)."""
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "weight": s["weight"],
            "description": f"{s['failure']} A task stresses this when {lower(s['task'])}",
        }
        for s in skills(path)
    ]


SHAPE = "{sampled_shape}"
LENGTH = "{sampled_length}"
NO_LENGTH = (
    "Most requests are two to four sentences. A few are a\n"
    "  single line and a few are a long brief."
)
NO_SHAPE = (
    "A typical rubric has about 11 criteria; some requests need\n"
    "7 or fewer and some 18 or more. Let the\n"
    "size follow the need: 9 to 14 for most tasks, fewer only for a genuinely\n"
    "narrow request, never more than 20. About three in five criteria are\n"
    "explicit, one in five implicit and one in five avoid (two avoid criteria\n"
    "per rubric is typical, four the most)."
)


def sample_shapes(shapes, domain, rng, tasks=3, max_criteria=20, max_avoid=4):
    """One rubric shape per task (criteria, implicit, avoid), drawn from the rubric shapes of the document's
    domain (all domains when it has fewer than five). A shape above the size limit is scaled down to it."""
    pool = [s for s in shapes if s["domain"] == domain]
    if len(pool) < 5:
        pool = list(shapes)
    plans = []
    for shape in rng.choices(pool, k=tasks):
        size = min(shape["criteria"], max_criteria)
        scale = size / shape["criteria"]
        avoid = min(max_avoid, round(shape["avoid"] * scale))
        implicit = min(size - avoid - 1, round(shape["implicit"] * scale))
        plans.append({"criteria": size, "implicit": max(0, implicit), "avoid": avoid})
    return plans


def sample_lengths(plan, rng, tasks=3):
    """One request length in words per task: log-normal around `median` with `sigma` (of the log), drawn
    again until it is within [min, max]."""
    lengths = []
    while len(lengths) < tasks:
        words = round(plan["median"] * math.exp(rng.gauss(0, plan["sigma"])))
        if plan["min"] <= words <= plan["max"]:
            lengths.append(words)
    return lengths


def length_lines(lengths):
    """The per-task request length as prose, or the general sentence when no length was drawn."""
    if not lengths:
        return NO_LENGTH
    planned = ", ".join(
        f"task {number} about {words} words" for number, words in enumerate(lengths, 1)
    )
    return (
        "Each request has a planned length, uneven on purpose, as real\n"
        "  requests are: " + planned + ". Stay within a fifth\n"
        "  of it and keep the voice's tone at that length. A short request is\n"
        "  a plain ask with only the case inputs it needs; a long one has room\n"
        "  for background."
    )


def shape_lines(plans):
    """The per-task rubric plan as prose, or the general sentence when no plan was drawn."""
    if not plans:
        return NO_SHAPE

    def count(n, word):
        return f"{n} {word}" if n != 1 else f"1 {word}"

    lines = [
        f"- Task {number}: about {plan['criteria']} criteria, of which {count(plan['implicit'], 'implicit')} and "
        f"{count(plan['avoid'], 'avoid')}."
        for number, plan in enumerate(plans, 1)
    ]
    return (
        "Each task's rubric follows the plan below, which gives the number of\n"
        "criteria and how many of them are implicit and avoid; the rest are\n"
        "explicit. The plans are uneven on purpose, as real rubrics are. Stay\n"
        "within two of the planned number of criteria. Shape the request's need\n"
        "so that it carries a rubric of that size: a large plan needs a broad\n"
        "need, never padding.\n" + "\n".join(lines)
    )


def render_slot(conditioning, prompts=PROMPTS, files=None):
    """The text that replaces the conditioning slot. `conditioning` is a pair's slot value: `modes` (the
    sampled skills) when skill conditioning is on, `failures` (the document's hard spots) when failure
    conditioning is on. The skill block comes first (empty when no skill was sampled), then the student's
    observed failures on the document; with neither the slot is empty.
    `files` are the run's prompt files (prompt_files); the default ones when not given."""
    unknown = sorted(set(conditioning) - {"modes", "failures"})
    if unknown:
        raise ValueError(f"Unknown conditioning: {unknown}")
    files = files or prompt_files(settings())
    block, failures = "", ""
    modes = conditioning.get("modes")
    if modes and modes.get("definitions"):
        text = yaml.safe_load((Path(prompts) / files["skill_slot"]).read_text())["text"]
        block = text.replace(
            "{sampled_failure_modes}", skill_lines(modes, skills(PROJECT / files["skills"]))
        )
    if "failures" in conditioning:
        slot = yaml.safe_load((Path(prompts) / "slot-failure.yaml").read_text())
        # One line of advice points at the skill block, so it is only shown below one.
        failures = (
            slot["text"]
            .replace("{with_skills}\n", slot["with_skills"] if block else "")
            .replace("{failures}", failure_lines(conditioning["failures"]))
        )
    return "\n\n".join(filter(None, [block, failures]))


def author_prompt(pair, count=3, prompts=PROMPTS, files=None):
    """The author prompt for one document. The conditioning changes only what replaces the slot.
    `files` are the run's prompt files (prompt_files); the default ones when not given."""
    files = files or prompt_files(settings())
    text = yaml.safe_load((Path(prompts) / files["author"]).read_text())["user"]
    if text.count(SLOT) != 1:
        raise ValueError("The author prompt must contain the conditioning slot exactly once")
    slot = render_slot(pair["conditioning"], prompts, files)
    text = text.replace(SLOT, slot + "\n\n" if slot else "")
    text = text.replace(SHAPE, shape_lines(pair.get("shape")))
    text = text.replace(LENGTH, length_lines(pair.get("request_words")))
    return text.replace("{count}", str(count)).replace(
        "{sampled_user}", json.dumps(pair["tuple"], ensure_ascii=False)
    )


def validator_feedback(problems, tasks, prompts=PROMPTS):
    """The retry message: the broken rules per task, then the previous tasks."""
    text = yaml.safe_load((Path(prompts) / "validator-feedback.yaml").read_text())["text"]
    lines = "\n".join(
        f"- task {number}: {problem}"
        for number, found in sorted(problems.items())
        for problem in found[:12]
    )
    return "\n\n" + text.replace("{problems}", lines).replace(
        "{previous}", json.dumps(tasks, ensure_ascii=False)
    )
