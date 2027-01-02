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

"""Render OpenAI-format SFT records once with the model's chat template, for NeMo-RL.

Each input record holds ``messages`` and, optionally, ``tools`` and ``metadata``.
NeMo-RL's ``openai_format`` path renders a conversation one message at a time
and joins the new text of each render. That join breaks where a template
renders earlier messages differently once later ones follow: Nemotron 3.5
Super's puts back-to-back tool results in one turn, so the join keeps a stray
``<|im_end|>`` and cuts the next ``<tool_response>`` tag. Until NeMo-RL renders
each conversation once, this step does:

- An assistant turn trains on what the model writes after its generation
  prompt, through the end of the turn, which must be a special token. The
  render up to that prompt and the render through the turn must both start the
  full render.
- An assistant turn that does not start with the generation prompt, such as
  one without reasoning under a thinking template, stays context.
- The turns are written as messages that NeMo-RL's passthrough template joins
  back unchanged, and their tokens must equal the whole conversation's, since
  NeMo-RL tokenizes each message apart.

A tool call's arguments become their object before rendering, as Nemotron's
templates iterate them, and a message without text gets empty content, since a
template would print ``None``. A record of ``max_tokens`` or more tokens is
dropped: NeMo-RL would keep it but train on none of it. The tokenizer loads as
NeMo-RL loads it, and a ``.jinja`` chat template replaces the tokenizer's own.

Records render in batches across the CPUs the job may use, in forked processes
that share the loaded tokenizer, and keep their order.

Writes ``train.jsonl``, ``validation.jsonl``, ``dropped.jsonl`` (each dropped
record's split, line, reason and metadata) and ``report.json``, then fails if a
split keeps no record or drops more than ``max_dropped_share`` of its records,
or leaves that share of its assistant turns untrained. The step runs in the
NeMo-RL image, so it needs only the standard library and ``transformers``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

from nvflow.stages.data.chunks import atomic_output, atomic_write_json

SPLITS = ("train", "validation")
# Records per process in one batch, which bounds the records held in memory.
BATCH_PER_WORKER = 64


class Template(Protocol):
    """Renders a conversation with a chat template and encodes text as token IDs."""

    special_ids: frozenset[int]

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        generation: bool = False,
    ) -> str: ...

    def encode(self, text: str) -> list[int]: ...


class ChatTemplate:
    """A tokenizer and its chat template, loaded as NeMo-RL loads them."""

    def __init__(
        self,
        tokenizer: str,
        *,
        chat_template: str | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        # Forked workers share this tokenizer; its own thread pool would not survive a fork.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        if chat_template:
            self._tokenizer.chat_template = Path(chat_template).read_text(encoding="utf-8")
        self._kwargs = dict(chat_template_kwargs or {})
        # A template can end turns with a special token that is not one of the
        # tokenizer's named special tokens, as Gemma 3 does with <end_of_turn>.
        self.special_ids = frozenset(self._tokenizer.all_special_ids) | {
            token_id
            for token_id, token in self._tokenizer.added_tokens_decoder.items()
            if token.special
        }

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        generation: bool = False,
    ) -> str:
        return self._tokenizer.apply_chat_template(
            list(messages),
            tools=list(tools) if tools else None,
            tokenize=False,
            add_generation_prompt=generation,
            **self._kwargs,
        )

    def encode(self, text: str) -> list[int]:
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]


class UnrenderableRecordError(Exception):
    """A record that cannot be written as turns; ``reason`` is its count in the report."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def template_input(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``record``'s messages, tools and metadata as a chat template takes them."""
    messages = []
    for message in record["messages"]:
        message = dict(message)
        if message.get("content") is None:
            message["content"] = ""
        if message.get("tool_calls"):
            message["tool_calls"] = [_object_arguments(call) for call in message["tool_calls"]]
        messages.append(message)
    converted = {"messages": messages, "tools": list(record.get("tools") or [])}
    if "metadata" in record:
        converted["metadata"] = record["metadata"]
    return converted


def _object_arguments(call: Mapping[str, Any]) -> dict[str, Any]:
    function = dict(call["function"])
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError(f"tool call {call.get('id')!r}: arguments are not a JSON object")
    return {**call, "function": {**function, "arguments": arguments}}


def rendered_record(
    record: Mapping[str, Any], template: Template
) -> tuple[dict[str, Any], int, int]:
    """Render a ``template_input`` record once as turns.

    Returns the rendered record, its token count and its untrained assistant
    turns, or raises :class:`UnrenderableRecordError`.
    """
    messages, tools = record["messages"], record["tools"] or None
    full = template.render(messages, tools)
    targets: list[tuple[int, int]] = []
    untrained = 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        through = template.render(messages[: index + 1], tools)
        if not full.startswith(through):
            raise UnrenderableRecordError("history_rerendered")
        prompt = template.render(messages[:index], tools, generation=True)
        end = len(through.rstrip("\n"))
        if full.startswith(prompt) and len(prompt) < end:
            targets.append((len(prompt), end))
        else:
            untrained += 1
    if not targets:
        raise UnrenderableRecordError("no_trained_turn")
    turns: list[dict[str, str]] = []
    cursor = 0
    for start, end in targets:
        turns.append({"role": "user", "content": full[cursor:start]})
        turns.append({"role": "assistant", "content": full[start:end]})
        cursor = end
    pieces = [template.encode(turn["content"]) for turn in turns]
    tokens = template.encode(full[:cursor])
    if [token for piece in pieces for token in piece] != tokens:
        raise UnrenderableRecordError("turn_splits_a_token")
    if any(not piece or piece[-1] not in template.special_ids for piece in pieces[1::2]):
        raise UnrenderableRecordError("turn_left_open")
    rendered: dict[str, Any] = {"messages": turns}
    if "metadata" in record:
        rendered["metadata"] = record["metadata"]
    return rendered, len(tokens), untrained


def available_cpus() -> int:
    """Return the number of CPUs this process may run on."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _render(record: dict[str, Any], template: Template) -> dict[str, Any]:
    """Return a record's rendered form and counts, or why it cannot render."""
    try:
        converted = template_input(record)
        rendered, length, untrained = rendered_record(converted, template)
    except UnrenderableRecordError as error:
        return {"reason": error.reason}
    except Exception as error:
        return {"error": repr(error)}
    turns = sum(message["role"] == "assistant" for message in converted["messages"])
    return {"rendered": rendered, "length": length, "turns": turns, "untrained": untrained}


_worker_template: Template | None = None


def _adopt(template: Template) -> None:
    global _worker_template
    _worker_template = template


def _render_in_worker(record: dict[str, Any]) -> dict[str, Any]:
    assert _worker_template is not None
    return _render(record, _worker_template)


Renderer = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]


@contextmanager
def _renderer(template: Template, workers: int) -> Iterator[Renderer]:
    """Yield a function that renders a batch of records, in order, in ``workers`` processes."""
    if workers == 1:
        yield lambda records: [_render(record, template) for record in records]
        return
    # A forked worker inherits the loaded template instead of unpickling it, and a
    # worker that dies fails the render instead of leaving it waiting.
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_adopt,
        initargs=(template,),
    ) as pool:
        yield lambda records: list(pool.map(_render_in_worker, records, chunksize=8))


def _records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except json.JSONDecodeError as error:
                    raise SystemExit(f"{path}: line {number} is not JSON: {error}") from None


def _lengths(lengths: list[int]) -> dict[str, int]:
    ordered = sorted(lengths)

    def rank(share: float) -> int:
        return ordered[max(math.ceil(share * len(ordered)) - 1, 0)]

    return {"median": rank(0.5), "p95": rank(0.95), "p99": rank(0.99), "max": ordered[-1]}


def convert(
    source: Path,
    destination: Path,
    *,
    template: Template,
    max_tokens: int,
    max_records: int | None = None,
    workers: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Write ``source``'s first ``max_records`` records, rendered, to ``destination``.

    Returns their counts and the dropped records' lines, reasons and metadata.
    """
    lengths: list[int] = []
    dropped: list[dict[str, Any]] = []
    written = turns = untrained = 0
    records = islice(_records(source), max_records)
    with atomic_output(destination) as sink, _renderer(template, workers) as render:
        while batch := list(islice(records, BATCH_PER_WORKER * workers)):
            outcomes = render([record for _, record in batch])
            for (number, record), outcome in zip(batch, outcomes, strict=True):
                if "error" in outcome:
                    raise SystemExit(f"{source}: line {number}: {outcome['error']}")
                reason = outcome.get("reason", "")
                if not reason:
                    lengths.append(outcome["length"])
                    reason = "too_long" if outcome["length"] >= max_tokens else ""
                if reason:
                    dropped.append(
                        {"line": number, "reason": reason, "metadata": record.get("metadata")}
                    )
                    continue
                sink.write(json.dumps(outcome["rendered"], ensure_ascii=False) + "\n")
                written += 1
                turns += outcome["turns"]
                untrained += outcome["untrained"]
    stats: dict[str, Any] = {
        "records": written + len(dropped),
        "written": written,
        "dropped": dict(Counter(row["reason"] for row in dropped)),
        "assistant_turns": turns,
        "untrained_turns": untrained,
    }
    if lengths:
        stats["tokens"] = _lengths(lengths)
    return stats, dropped


def _problems(split: str, stats: Mapping[str, Any], max_dropped_share: float) -> list[str]:
    if not stats["written"]:
        return [f"no {split} record is left"]
    problems = []
    dropped = stats["records"] - stats["written"]
    if dropped > max_dropped_share * stats["records"]:
        problems.append(f"{split} drops {dropped} of {stats['records']} records")
    if stats["untrained_turns"] > max_dropped_share * stats["assistant_turns"]:
        problems.append(
            f"{split} leaves {stats['untrained_turns']} of {stats['assistant_turns']} "
            "assistant turns untrained"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True, help="the model's tokenizer path")
    parser.add_argument("--chat_template", help="a .jinja file replacing the tokenizer's template")
    parser.add_argument("--chat_template_kwargs", default="{}", help="JSON object")
    parser.add_argument(
        "--max_tokens", type=int, required=True, help="drop records of this many tokens or more"
    )
    parser.add_argument("--max_records", type=int, help="render each split's first records only")
    parser.add_argument(
        "--workers",
        type=int,
        default=available_cpus(),
        help="processes that render records (default: the CPUs this job may use)",
    )
    parser.add_argument(
        "--max_dropped_share",
        type=float,
        default=0.05,
        help="fail above this share of dropped records or untrained assistant turns",
    )
    args = parser.parse_args(argv)
    kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(kwargs, dict):
        parser.error("--chat_template_kwargs must be a JSON object")
    for flag in ("max_tokens", "max_records", "workers"):
        value = getattr(args, flag)
        if value is not None and value < 1:
            parser.error(f"--{flag} must be positive")
    if not 0 <= args.max_dropped_share <= 1:
        parser.error("--max_dropped_share must be between 0 and 1")

    template = ChatTemplate(
        args.tokenizer, chat_template=args.chat_template, chat_template_kwargs=kwargs
    )
    report: dict[str, Any] = {
        "max_tokens": args.max_tokens,
        "max_records": args.max_records,
        "max_dropped_share": args.max_dropped_share,
        "workers": args.workers,
    }
    dropped: list[dict[str, Any]] = []
    for split in SPLITS:
        report[split], split_dropped = convert(
            getattr(args, split),
            args.output_dir / f"{split}.jsonl",
            template=template,
            max_tokens=args.max_tokens,
            max_records=args.max_records,
            workers=args.workers,
        )
        dropped += [{"split": split, **row} for row in split_dropped]
    with atomic_output(args.output_dir / "dropped.jsonl") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in dropped)
    atomic_write_json(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2))
    problems = [
        problem
        for split in SPLITS
        for problem in _problems(split, report[split], args.max_dropped_share)
    ]
    if problems:
        raise SystemExit("; ".join(problems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
