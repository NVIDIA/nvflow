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
"""Write a NeMo Gym generation's replies beside their input rows, for the next steps.

Every input row gets the reply to the prompt it renders, so rows that render
the same prompt share the one reply Gym generated for it. A row keeps its own
fields and gains the reply under ``generation_key``, and ``reasoning_content``
when the model returned reasoning. One reply per row lands in ``output.jsonl``;
with repeats, or with ``--numbered``, reply ``i`` of every row lands in
``output-rs{i}.jsonl``. A row without its replies, or a reply to no row, fails
the step.

    python -m nvfinance.utils.shared.gym_replies --input_file FILE --prompt_config FILE \\
        --rollouts FILE --output_dir DIR [--generation_key KEY] [--num_repeats N] [--numbered]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from nvflow.stages.sdg.document_grounded.responses_api import (
    compute_join_id,
    from_rollout_output,
    load_prompt_template,
    render_prompt,
    to_responses_api,
)


def output_names(num_repeats: int, *, numbered: bool = False) -> list[str]:
    """Return the files that hold ``num_repeats`` replies per row."""
    if num_repeats == 1 and not numbered:
        return ["output.jsonl"]
    return [f"output-rs{index}.jsonl" for index in range(num_repeats)]


def _prompt_ids(input_file: str | Path, prompt_config: str | Path) -> tuple[list[dict], list[str]]:
    """Return the input rows and the join ID of the prompt each renders, as the render does."""
    system_template, user_template = load_prompt_template(prompt_config)
    rows: list[dict[str, Any]] = []
    join_ids: list[str] = []
    with open(input_file, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            system = render_prompt(row, system_template) if system_template else None
            request = to_responses_api(row, render_prompt(row, user_template), system)
            rows.append(row)
            join_ids.append(compute_join_id(request))
    return rows, join_ids


def convert(
    input_file: str | Path,
    prompt_config: str | Path,
    rollouts: str | Path,
    output_dir: str | Path,
    *,
    generation_key: str = "generation",
    num_repeats: int = 1,
    numbered: bool = False,
) -> int:
    """Write each input row with its replies from ``rollouts``; return the row count."""
    rows, join_ids = _prompt_ids(input_file, prompt_config)
    prompts = set(join_ids)
    replies: dict[str, dict[int, dict[str, Any]]] = {}
    with open(rollouts, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rollout = json.loads(line)
            join_id = compute_join_id(rollout)
            if join_id not in prompts:
                raise ValueError(f"{rollouts}: a reply answers no input row's prompt")
            repeat = int(rollout.get("_ng_rollout_index", 0))
            prompt_replies = replies.setdefault(join_id, {})
            if not 0 <= repeat < num_repeats or repeat in prompt_replies:
                raise ValueError(f"{rollouts}: unexpected or repeated reply {repeat} to a prompt")
            prompt_replies[repeat] = from_rollout_output(
                {"response": rollout.get("response") or {}}, generation_key=generation_key
            )

    missing = sum(num_repeats - len(replies.get(join_id, {})) for join_id in prompts)
    if missing:
        raise ValueError(
            f"{rollouts}: {missing} of {len(prompts) * num_repeats} replies are missing"
        )

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for repeat, name in enumerate(output_names(num_repeats, numbered=numbered)):
        path = directory / name
        partial = path.with_name(f"{name}.tmp")
        with open(partial, "w", encoding="utf-8") as stream:
            for row, join_id in zip(rows, join_ids, strict=True):
                reply = replies[join_id][repeat]
                stream.write(json.dumps({**row, **reply}, ensure_ascii=False) + "\n")
        os.replace(partial, path)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--prompt_config", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--generation_key", default="generation")
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument("--numbered", action="store_true")
    args = parser.parse_args(argv)
    count = convert(
        args.input_file,
        args.prompt_config,
        args.rollouts,
        args.output_dir,
        generation_key=args.generation_key,
        num_repeats=args.num_repeats,
        numbered=args.numbered,
    )
    print(f"Wrote {args.num_repeats} reply file(s) for {count} rows to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
