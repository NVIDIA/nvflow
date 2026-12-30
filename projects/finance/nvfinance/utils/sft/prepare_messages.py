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
"""Turn SDG rows into OpenAI-format SFT conversations, as NeMo-Skills' prepare_data did.

Each row becomes a user turn, the prompt config filled with the row's fields,
and an assistant turn holding the row's ``generation``, with its
``reasoning_content`` as ``thinking``, the key NeMo-Skills gave the chat
template. A row that repeats an earlier row's (problem, generation) pair is
dropped. Each record keeps the row's ``question_type`` for a stratified split
and its ``uuid`` in ``metadata``.

    python -m nvfinance.utils.sft.prepare_messages --input_dir DIR \\
        --prompt_config FILE --output_file FILE
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from nvflow.stages.sdg.document_grounded.responses_api import (
    load_prompt_template,
    render_prompt,
)


def conversation(
    row: dict[str, Any], system_template: str | None, user_template: str
) -> dict[str, Any]:
    """Return one row's SFT record."""
    messages: list[dict[str, Any]] = []
    if system_template is not None:
        messages.append({"role": "system", "content": render_prompt(row, system_template)})
    messages.append({"role": "user", "content": render_prompt(row, user_template)})
    reply: dict[str, Any] = {"role": "assistant", "content": row["generation"]}
    if row.get("reasoning_content") is not None:
        reply["thinking"] = row["reasoning_content"]
    messages.append(reply)
    return {
        "messages": messages,
        "question_type": row.get("question_type"),
        "metadata": {"uuid": row.get("uuid")},
    }


def prepare(input_dir: str | Path, prompt_config: str | Path, output_file: str | Path) -> int:
    """Write the conversations of every ``*.jsonl`` in ``input_dir``; return their count."""
    system_template, user_template = load_prompt_template(prompt_config)
    inputs = sorted(Path(input_dir).glob("*.jsonl"))
    if not inputs:
        raise ValueError(f"{input_dir} holds no .jsonl files")
    seen: set[tuple[str, str]] = set()
    count = 0
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    with open(partial, "w", encoding="utf-8") as stream:
        for input_path in inputs:
            with open(input_path, encoding="utf-8") as rows:
                for number, line in enumerate(rows, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        key = (row["problem"], row["generation"])
                    except (json.JSONDecodeError, KeyError) as error:
                        raise ValueError(f"{input_path}: line {number}: {error!r}") from None
                    if key in seen:
                        continue
                    seen.add(key)
                    record = conversation(row, system_template, user_template)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    os.replace(partial, path)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--prompt_config", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args(argv)
    count = prepare(args.input_dir, args.prompt_config, args.output_file)
    print(f"Wrote {count} SFT conversations to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
