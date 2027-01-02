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
import json
import os
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from nvfinance.utils.sft.sequence_batcher import process_line


class _WordTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[str]]:
        return {"input_ids": text.split()}


def test_rendered_turns_count_every_message() -> None:
    line = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "one two"},
                {"role": "assistant", "content": "three"},
            ]
        }
    )

    result = process_line(line, _WordTokenizer())

    assert result is not None
    record, length = result

    assert length == 3
    assert record["total_token_length"] == 3


def test_processes_bucket_what_one_process_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nvfinance.utils.sft import sequence_batcher

    lines = [
        json.dumps({"messages": [{"role": "user", "content": "word " * size}]})
        for size in (1, 5, 12, 3, 30, 8) * 3
    ]
    source = tmp_path / "train.jsonl"
    source.write_text("\n".join([*lines, "not json", ""]) + "\n", encoding="utf-8")
    monkeypatch.setattr(sequence_batcher, "BATCH_PER_WORKER", 2)
    outputs = {}
    for workers in (1, 3):
        output = tmp_path / f"workers-{workers}"
        output.mkdir()
        counts = sequence_batcher.process_file(
            source, output, [4, 10], _WordTokenizer(), workers=workers
        )
        files = {path.name: path.read_text() for path in sorted(output.iterdir())}
        outputs[workers] = (counts, files)

    assert outputs[1][0] == {4: 6, 10: 6, "overflow": 6}
    assert outputs[3] == outputs[1]


def _die(line: str) -> None:
    os._exit(1)


def test_a_worker_that_dies_fails_the_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nvfinance.utils.sft import sequence_batcher

    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"messages": [{"role": "user", "content": "one two"}]}) + "\n")
    monkeypatch.setattr(sequence_batcher, "_count_in_worker", _die)

    with pytest.raises(BrokenProcessPool):
        sequence_batcher.process_file(source, tmp_path, [4], _WordTokenizer(), workers=2)
