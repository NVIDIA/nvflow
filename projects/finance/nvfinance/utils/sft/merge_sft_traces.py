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

"""Merge SFT trace sets into one shuffled training file in the chat format data intake reads.

``traces`` are ``traces.jsonl`` files from ``select_traces``. ``rollouts`` are files of
raw Gym rollouts kept one per question, as in the VALS no-web SFT set: each record holds
the request in ``responses_create_params``, the response in ``rollout``, and the
question's ``case_id``, ``question``, ``preferred_answer`` and ``question_type``. They
go through ``select_traces``' own conversion, so both kinds come out alike; one that
ends in a text answer instead of a submission keeps it, and one ending in neither is
dropped. ``validation`` sets become the validation file.

A training trace is dropped when it opened a filing dated after its question's as-of
date, or its question names a later date, quarter, or filing year; when its question
is already in a validation set, an ``exclude`` file, or an earlier training set, with
case and whitespace folded. A training or validation trace is also dropped when any
message names a Chinese AI lab or model, when the teacher's own text holds Chinese,
Japanese or Korean characters, when its reasoning talks about the grader and its
answer adds an alternative answer, when it ran out of its time budget and its last
reasoning answers from memory, when it opens a page through a proxy that gets around
blocks, when it makes 60 or more tool calls, or when, offered no web_search tool, it
opens a search engine's results page. The job fails when a trace has no tools, as a
``traces.jsonl`` written before ``select_traces`` kept them has, when a training trace has
no question text, when no training trace is left, or when fewer than 90% of the
training traces end with the submission. The teacher names itself in its
reasoning ("Kimi should ..."); the name becomes
"I" where the grammar is certain, before a modal verb or a listed verb with a known
first-person form, and "Nemotron" everywhere else. Where the teacher introduces itself
as a model ("I'm ChatGPT"), in its reasoning, answers or call arguments, the model
becomes "Nemotron" and a maker named in the same sentence "NVIDIA". Prompts and tool
outputs keep their text.

Each record is ``{"metadata", "tools", "messages"}``. An assistant message keeps its
reasoning in ``reasoning_content`` and its text in ``content``, null when it has none,
and its calls' arguments as JSON strings; a tool result names its tool. Writes
``train.jsonl``, shuffled with ``seed``, ``validation.jsonl`` and ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import orjson

from nvfinance.utils.sft.select_teacher_traces import (
    FINAL_ANSWER_TOOL,
    WEB_SEARCH_TOOL,
    as_of_date,
    rollout_facts,
    trace_messages,
    trace_tools,
)
from nvflow.utils.jsonl import iter_jsonl, write_jsonl

TEACHER_NAME = "Kimi"
FALLBACK_NAME = "Nemotron"
_NAMED = re.compile(
    rf"\b{TEACHER_NAME}\b(?P<possessive>['’]s)?(?:(?P<gap>[ \t]+)(?P<word>[A-Za-z]+(?:['’][a-z]+)?))?"
)
# After a preposition the name is an object ("the question for Kimi is"), never "I".
_AFTER_PREPOSITION = re.compile(
    r"\b(?:for|to|of|with|by|from|about|on|at|into)[ \t]+\Z", re.IGNORECASE
)
_MODALS = frozenset(
    {
        "should",
        "will",
        "can",
        "must",
        "may",
        "might",
        "could",
        "would",
        "shall",
        "cannot",
        "can't",
        "won't",
        "shouldn't",
        "wouldn't",
        "couldn't",
    }
)
# Each verb's form after "I"; a past tense is the same for every person.
_VERBS = {
    "has": "have",
    "is": "am",
    "isn't": "am not",
    "was": "was",
    "wasn't": "wasn't",
    "does": "do",
    "doesn't": "don't",
    "did": "did",
    "didn't": "didn't",
    "needs": "need",
    "wants": "want",
    "knows": "know",
    "thinks": "think",
    "sees": "see",
    "finds": "find",
    "found": "found",
    "gets": "get",
    "got": "got",
    "uses": "use",
    "used": "used",
    "tries": "try",
    "plans": "plan",
    "decides": "decide",
    "recalls": "recall",
    "retrieves": "retrieve",
    "responds": "respond",
    "extracted": "extracted",
    "believes": "believe",
    "suspects": "suspect",
    "notes": "note",
    "expects": "expect",
    "prefers": "prefer",
    "intends": "intend",
}
_MODEL_NAMES = r"Kimi|ChatGPT|GPT-?\d(?:\w|\.\d)*|Claude|Gemini|Qwen|DeepSeek|Llama|Grok|Mistral"
_MAKERS = (
    r"Moonshot AI|OpenAI|Anthropic|Google DeepMind|Google|DeepSeek|Alibaba Cloud|Alibaba|Meta|"
    r"xAI|Mistral AI|月之暗面"
)
# A self-introduction runs to the end of its sentence, where a maker may follow.
_INTRODUCTION = re.compile(
    rf"\b(?P<lead>I['’]m|I am|[Mm]y name is)(?P<gap>\s+)"
    rf"(?:(?P<model>{_MODEL_NAMES})\b|(?P<kind>an? (?:AI|large language model|language model|assistant)\b))"
    r"(?P<rest>(?:(?![.!?](?:\s|$))[^\n])*)"
)
_MAKER = re.compile(
    rf"\b(?P<verb>(?:developed|created|made|built|trained) by)(?P<gap>\s+)(?:{_MAKERS})\b"
    r"(?:\s*\([^)\n]*\))?"
)
# A version may follow a name directly, as in Qwen2.5, GLM-4v or Yi-34B.
_CHINESE_LAB = re.compile(
    r"\b(?:Moonshot AI|Kimi|DeepSeek|Deepseek|Qwen|Tongyi|Zhipu|ChatGLM|MiniMax|Baichuan|01\.AI|"
    r"ERNIE(?: Bot)?|Ernie Bot|Hunyuan|Doubao)(?![a-z])|\bKIMI\b|\b(?:GLM|Yi)-\d|月之暗面|深度求索|通义"
)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_GRADER = re.compile(
    r"\b(?:evaluators?|graders?|grading|auto-?graders?|rubrics?|the judge|evaluation expects|"
    r"expected answer|reference answer)\b",
    re.IGNORECASE,
)
_ALTERNATIVE = re.compile(
    r"\b(?:alternative (?:answer|reading|interpretation|basis|calculation|measure)s?|"
    r"if [^.\n]{0,60}\b(?:is|was|were) (?:intended|meant)|strictly speaking|"
    r"on (?:a|an|the) (?:different|alternative|broader|narrower) (?:basis|reading)|"
    r"other (?:possible )?readings?)\b",
    re.IGNORECASE,
)
_BUDGET = re.compile(r"Time budget exhausted", re.IGNORECASE)
_FROM_MEMORY = re.compile(
    r"\b(?:from (?:my )?memory|internal knowledge|(?:my|own|latent|public|accessible|prior) (?:knowledge|recall)|"
    r"recall (?:from|actual|exact|the)|I(?:['’]ll| will)? (?:recall|remember)|best guess|"
    r"known (?:public )?filing|training data)\b",
    re.IGNORECASE,
)
# Services that fetch a page on the caller's behalf to get around blocks and paywalls;
# the Wayback Machine, which shows a page as of a past date, isn't one.
_PROXY = re.compile(
    r"translate\.goog|r\.jina\.ai|webcache\.googleusercontent|archive\.(?:ph|today|is)\b|12ft\.io|"
    r"removepaywall|outline\.com",
    re.IGNORECASE,
)
_MANY_TOOL_CALLS = 60
# Search engines' results pages, by host, path and the query's parameters; their
# other pages, such as Google Finance, redirects and translations, aren't searches.
_RESULTS_PAGES = tuple(
    (re.compile(host), re.compile(path), parameters)
    for host, path, parameters in (
        (r"(?:^|\.)google\.[a-z.]+$", r"^/search/?$", ("q",)),
        (r"(?:^|\.)bing\.com$", r"^/(?:news/|images/|videos/)?search/?$", ("q",)),
        (r"(?:^|\.)duckduckgo\.com$", r"^/(?:html/?|lite/?)?$", ("q",)),
        (r"(?:^|\.)yahoo\.com$", r"^/search", ("p", "q")),
        (r"(?:^|\.)baidu\.com$", r"^/s$", ("wd", "word")),
        (r"(?:^|\.)yandex\.[a-z]+$", r"^/search/?$", ("text",)),
        (r"^search\.brave\.com$", r"^/search$", ("q",)),
        (r"(?:^|\.)ecosia\.org$", r"^/search$", ("q",)),
        (r"(?:^|\.)startpage\.com$", r"^/(?:do|sp)/[ad]?search$", ("query", "q")),
        (r"(?:^|\.)mojeek\.com$", r"^/search$", ("q",)),
        (r"(?:^|\.)qwant\.com$", r"^/(?:search)?$", ("q",)),
        (r"(?:^|\.)aol\.com$", r"^/aol/search$", ("q",)),
    )
)
_THINK = re.compile(r"\A<think>\n(?P<reasoning>.*)\n</think>(?P<content>.*)\Z", re.DOTALL)
_AS_OF = re.compile(r"as if the current date is ([A-Z][a-z]+ \d{1,2}, \d{4})")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_YEAR = r"((?:19|20)\d{2})"
_NAMED_DATE = re.compile(rf"\b({'|'.join(_MONTHS)})\s+(?:(\d{{1,2}}),?\s+)?{_YEAR}\b")
_NUMERIC_DATE = re.compile(rf"\b(\d{{1,2}})/(\d{{1,2}})/{_YEAR}\b|\b{_YEAR}-(\d{{2}})-(\d{{2}})\b")
_QUARTER = re.compile(
    rf"\b(?:Q([1-4])|(first|second|third|fourth)\s+quarter(?:\s+of)?)\s+(?:fiscal\s+)?{_YEAR}\b",
    re.IGNORECASE,
)
_FILING_YEAR = re.compile(
    rf"\b(?:fiscal\s+(?:year\s+)?|FY\s?){_YEAR}\b"
    rf"|\b{_YEAR}\s+(?:proxy|annual report|Form\b|10-K|10-Q|8-K|DEF 14A)",
    re.IGNORECASE,
)
_ORDINALS = ("first", "second", "third", "fourth")
_QUARTER_ENDS = ((3, 31), (6, 30), (9, 30), (12, 31))


def _day(year: str, month: str | int, day: str | None) -> date | None:
    try:
        return date(int(year), int(month), int(day or 1))
    except ValueError:
        return None


def asks_after(question: str, as_of: date) -> bool:
    """Whether *question* names a date, quarter, or filing year after *as_of*.

    A later year alone, as in "notes due 2031", doesn't count: a filing from before
    the as-of date can name one.
    """
    for match in _NAMED_DATE.finditer(question):
        when = _day(match[3], _MONTHS.index(match[1]) + 1, match[2])
        if when is not None and when > as_of:
            return True
    for match in _NUMERIC_DATE.finditer(question):
        when = _day(match[3], match[1], match[2]) if match[1] else _day(*match.group(4, 5, 6))
        if when is not None and when > as_of:
            return True
    for match in _QUARTER.finditer(question):
        quarter = int(match[1]) if match[1] else _ORDINALS.index(match[2].lower()) + 1
        if date(int(match[3]), *_QUARTER_ENDS[quarter - 1]) > as_of:
            return True
    return any(int(match[1] or match[2]) > as_of.year for match in _FILING_YEAR.finditer(question))


def first_person(text: str, counts: Counter[str], named: list[str]) -> str:
    """Return *text* with the teacher's name as "I" where the grammar is certain, else "Nemotron"."""

    def rewrite(match: re.Match[str]) -> str:
        word = match["word"] or ""
        plain = word.lower().replace("’", "'")
        subject = not _AFTER_PREPOSITION.search(text, max(match.start() - 16, 0), match.start())
        if word and not match["possessive"] and subject:
            if plain in _MODALS:
                counts["I, before a modal verb"] += 1
                return f"I{match['gap']}{word}"
            if plain in _VERBS:
                counts["I, before a listed verb"] += 1
                form = _VERBS[plain]
                if "’" in word:
                    form = form.replace("'", "’")
                return f"I{match['gap']}{form}"
        counts[FALLBACK_NAME] += 1
        named.append(" ".join(text[max(match.start() - 60, 0) : match.end() + 60].split()))
        return FALLBACK_NAME + match.group(0)[len(TEACHER_NAME) :]

    return _NAMED.sub(rewrite, text)


def introductions(text: str, counts: Counter[str], introduced: list[str]) -> str:
    """Return *text* with each model introducing itself as Nemotron, made by NVIDIA."""

    def rewrite(match: re.Match[str]) -> str:
        rest, makers = _MAKER.subn(r"\g<verb>\g<gap>NVIDIA", match["rest"])
        if not match["model"] and not makers:
            return match.group(0)
        model = FALLBACK_NAME if match["model"] else match["kind"]
        if match["model"]:
            counts[f"{FALLBACK_NAME}, where the teacher introduces itself"] += 1
        if makers:
            counts["NVIDIA, as the teacher's maker"] += makers
        rewritten = f"{match['lead']}{match['gap']}{model}{rest}"
        introduced.append(" ".join(rewritten.split()))
        return rewritten

    return _INTRODUCTION.sub(rewrite, text)


def _rewritten(value: Any, rewrite: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return rewrite(value)
    if isinstance(value, list):
        return [_rewritten(item, rewrite) for item in value]
    if isinstance(value, dict):
        return {key: _rewritten(item, rewrite) for key, item in value.items()}
    return value


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def _submission(message: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return a message's last call when it is the submission."""
    calls = message.get("tool_calls") or []
    if calls and calls[-1]["function"]["name"] == FINAL_ANSWER_TOOL:
        return calls[-1]["function"]
    return None


def _answer(message: Mapping[str, Any]) -> str:
    submission = _submission(message)
    if submission is None:
        return str(message.get("content") or "")
    return str(json.loads(submission["arguments"]).get("final_result") or "")


def content_problem(record: Mapping[str, Any]) -> str | None:
    """Return why an intake record mustn't be trained on, or None."""
    teacher: list[str] = []
    others: list[str] = []
    outputs: list[str] = []
    calls: list[Mapping[str, Any]] = []
    for message in record["messages"]:
        if message["role"] != "assistant":
            others.append(str(message["content"]))
            if message["role"] == "tool":
                outputs.append(str(message["content"]))
            continue
        teacher += [message.get("reasoning_content") or "", message.get("content") or ""]
        for call in message.get("tool_calls") or []:
            calls.append(call["function"])
            teacher += _strings(json.loads(call["function"]["arguments"]))
    pages = [
        str(json.loads(call["arguments"]).get("url") or "")
        for call in calls
        if call["name"] == "parse_html_page"
    ]
    if any(_CHINESE_LAB.search(text) for text in teacher + others):
        return "names a Chinese AI lab or model"
    if any(_CJK.search(text) for text in teacher):
        return "Chinese, Japanese or Korean characters in the teacher's text"
    reasoning = (
        m.get("reasoning_content") or "" for m in record["messages"] if m["role"] == "assistant"
    )
    if any(_GRADER.search(text) for text in reasoning) and _ALTERNATIVE.search(
        _answer(record["messages"][-1])
    ):
        return "hedges its answer for the grader"
    if any(_BUDGET.search(text) for text in outputs) and _FROM_MEMORY.search(
        record["messages"][-1].get("reasoning_content") or ""
    ):
        return "answers from memory after the time budget ran out"
    if any(_PROXY.search(page) for page in pages):
        return "fetches pages through a proxy"
    if sum(call["name"] != FINAL_ANSWER_TOOL for call in calls) >= _MANY_TOOL_CALLS:
        return f"{_MANY_TOOL_CALLS} or more tool calls"
    offered = {(tool.get("function") or {}).get("name") for tool in record.get("tools") or []}
    if WEB_SEARCH_TOOL not in offered and any(_results_page(page) for page in pages):
        return "searches the web without the web_search tool"
    return None


def _results_page(url: str) -> bool:
    page = urlparse(url)
    host, query = (page.hostname or "").lower(), parse_qs(page.query)
    return any(
        engine.search(host) and path.search(page.path or "/") and any(map(query.get, parameters))
        for engine, path, parameters in _RESULTS_PAGES
    )


def rollout_trace(record: Mapping[str, Any], dataset: str, teacher: str) -> dict[str, Any] | None:
    """Return a raw rollout record as a ``select_traces`` trace, or None if it never answered."""
    rollout = {
        "responses_create_params": record["responses_create_params"],
        "response": record["rollout"],
    }
    messages = trace_messages(rollout, submitted_only=False)
    if messages is None:
        return None
    prompt = " ".join(m["content"] for m in messages if m["role"] in ("system", "user"))
    found = _AS_OF.search(prompt)
    current_date = found.group(1) if found else None
    facts = rollout_facts(rollout, as_of_date(current_date))
    return {
        "messages": messages,
        "tools": trace_tools(rollout),
        "uuid": str(record["case_id"]),
        "question": record.get("question"),
        "expected_answer": record.get("preferred_answer"),
        "current_date": current_date,
        "source": record.get("_pool"),
        "question_type": record.get("question_type"),
        "dataset": dataset,
        "teacher": teacher,
        "rollout_index": None,
        "tool_calls": facts["tool_calls"],
        "output_tokens": facts["output_tokens"],
        "opened_later_filing": facts["opened_later_filing"],
        "opened_web_without_web_search": facts["opened_web_without_web_search"],
        "solved": None,
        "rollouts": None,
    }


def intake_record(
    trace: Mapping[str, Any], counts: Counter[str], named: list[str], introduced: list[str]
) -> dict[str, Any]:
    """Return a trace as a data intake record, with the teacher's name and self-introductions rewritten."""

    def introduce(text: str) -> str:
        return introductions(text, counts, introduced)

    tools_by_call: dict[str, str] = {}
    messages: list[dict[str, Any]] = []
    for message in trace["messages"]:
        role = message["role"]
        if role == "assistant":
            text = message.get("content") or ""
            parts = _THINK.match(text)
            reasoning = introduce(parts["reasoning"] if parts else "")
            content = introduce((parts["content"] if parts else text).strip())
            calls = []
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if not isinstance(function["arguments"], dict):
                    raise SystemExit(
                        f"{trace.get('uuid')}: a tool call's arguments aren't a JSON object, as "
                        "select_traces writes them; rerun select_traces"
                    )
                arguments = json.dumps(
                    _rewritten(function["arguments"], introduce), ensure_ascii=False
                )
                tools_by_call[call["id"]] = function["name"]
                calls.append(
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": function["name"], "arguments": arguments},
                    }
                )
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": content or None,
                "reasoning_content": first_person(reasoning, counts, named) or None,
            }
            if calls:
                assistant["tool_calls"] = calls
            messages.append(assistant)
            continue
        if role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": message["tool_call_id"],
                    "name": tools_by_call.get(message["tool_call_id"], ""),
                    "content": message["content"],
                }
            )
        else:
            messages.append({"role": role, "content": message["content"]})
    as_of = as_of_date(trace.get("current_date"))
    metadata = {
        "uuid": trace.get("uuid"),
        "question": trace.get("question"),
        "expected_answer": trace.get("expected_answer"),
        "as_of_date": as_of.isoformat() if as_of else None,
        "question_type": trace.get("question_type"),
        "source": trace.get("source"),
        "dataset": trace.get("dataset"),
        "teacher": trace.get("teacher"),
        "rollout_index": trace.get("rollout_index"),
        "tool_calls": trace.get("tool_calls"),
        "output_tokens": trace.get("output_tokens"),
        "opened_later_filing": trace.get("opened_later_filing"),
        "opened_web_without_web_search": trace.get("opened_web_without_web_search"),
        "teacher_solved": trace.get("solved"),
        "teacher_rollouts": trace.get("rollouts"),
    }
    return {"metadata": metadata, "tools": list(trace.get("tools") or []), "messages": messages}


def _question(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _require_tools(name: str, trace: Mapping[str, Any], *, raw: bool) -> None:
    if trace.get("tools"):
        return
    if raw:
        raise SystemExit(f"{name}: a rollout's request lists no tools")
    raise SystemExit(
        f"{name}: a trace has no tools, as traces.jsonl files written before "
        "select_traces kept them have; rerun select_traces"
    )


def _checked(
    trace: Mapping[str, Any], counts: Counter[str], named: list[str], introduced: list[str]
) -> tuple[dict[str, Any], str | None]:
    """Return a trace's intake record and what rules it out; count its rewrites if kept."""
    own_counts: Counter[str] = Counter()
    own_named: list[str] = []
    own_introduced: list[str] = []
    record = intake_record(trace, own_counts, own_named, own_introduced)
    problem = content_problem(record)
    if problem is None:
        counts.update(own_counts)
        named += own_named
        introduced += own_introduced
    return record, problem


def _training(
    traces: Mapping[str, Path], rollouts: Mapping[str, Path], teacher: str
) -> Iterator[tuple[str, dict[str, Any] | None, bool]]:
    """Yield each training set's name, its traces, and whether the set is raw rollouts."""
    for name, path in traces.items():
        for trace in iter_jsonl(path, on_error="raise"):
            yield name, trace, False
    for name, path in rollouts.items():
        for record in iter_jsonl(path, on_error="raise"):
            yield name, rollout_trace(record, name, teacher), True


def merge_sft_traces(
    traces: Mapping[str, Path],
    rollouts: Mapping[str, Path],
    validation: Mapping[str, Path],
    exclude: list[Path],
    output_dir: Path,
    *,
    teacher: str,
    seed: int,
    min_submitted: float = 0.9,
) -> dict[str, Any]:
    """Write ``train.jsonl``, ``validation.jsonl`` and ``report.json``; return the report."""
    names = [*traces, *rollouts, *validation]
    shared = sorted({name for name in names if names.count(name) > 1})
    if shared:
        raise SystemExit(f"each set needs its own name; {', '.join(shared)} names more than one")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    named: list[str] = []
    introduced: list[str] = []
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    held_out: set[str] = set()
    with write_jsonl(output_dir / "validation.jsonl") as stream:
        for name, path in validation.items():
            for trace in iter_jsonl(path, on_error="raise"):
                _require_tools(name, trace, raw=False)
                held_out.add(_question(trace.get("question")))
                record, problem = _checked(trace, counts, named, introduced)
                if problem:
                    by_dataset[name][problem] += 1
                    continue
                stream.write(record)
                by_dataset[name]["validation"] += 1
    excluded = {
        key
        for path in exclude
        for row in iter_jsonl(path, on_error="raise")
        if (key := _question(row.get("question") or row.get("problem")))
    }
    seen: set[str] = set()
    offsets: list[int] = []
    submitted = 0
    staging = output_dir / "train.unshuffled.jsonl"
    with staging.open("wb") as stream:
        for name, trace, raw in _training(traces, rollouts, teacher):
            stats = by_dataset[name]
            stats["records"] += 1
            if trace is None:
                stats["never answered"] += 1
                continue
            _require_tools(name, trace, raw=raw)
            key = _question(trace.get("question"))
            if not key:
                raise SystemExit(f"{name}: a trace has no question text")
            as_of = as_of_date(trace.get("current_date"))
            if trace.get("opened_later_filing"):
                stats["opened a filing dated after its as-of date"] += 1
                continue
            if as_of is not None and asks_after(str(trace["question"]), as_of):
                stats["asks about a date after its as-of date"] += 1
                continue
            if key in held_out or key in excluded:
                stats["a validation or excluded question"] += 1
                continue
            if key in seen:
                stats["a question an earlier set has"] += 1
                continue
            record, problem = _checked(trace, counts, named, introduced)
            if problem:
                stats[problem] += 1
                continue
            seen.add(key)
            offsets.append(stream.tell())
            stream.write(orjson.dumps(record) + b"\n")
            stats["train"] += 1
            submitted += _submission(trace["messages"][-1]) is not None
    if not offsets:
        staging.unlink()
        raise SystemExit("no training trace is left after the drops")
    share = submitted / len(offsets)
    if share < min_submitted:
        staging.unlink()
        raise SystemExit(
            f"{share:.1%} of the training traces end with the submission; "
            f"at least {min_submitted:.0%} must"
        )
    random.Random(seed).shuffle(offsets)
    with staging.open("rb") as source, (output_dir / "train.jsonl").open("wb") as target:
        for offset in offsets:
            source.seek(offset)
            target.write(source.readline())
    staging.unlink()
    report = {
        "seed": seed,
        "train": len(offsets),
        "train_ending_with_the_submission": {"traces": submitted, "share": round(share, 4)},
        "validation": sum(stats["validation"] for stats in by_dataset.values()),
        "excluded_questions": len(excluded),
        "by_dataset": {name: dict(stats) for name, stats in by_dataset.items()},
        "teacher_name": dict(counts),
        "named_nemotron": named,
        "self_introductions": introduced,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _paths(value: str, flag: str) -> dict[str, Path]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise SystemExit(f"{flag} must map names to files")
    return {str(name): Path(path) for name, path in parsed.items()}


def _files(value: str, flag: str) -> list[Path]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not all(isinstance(path, str) for path in parsed):
        raise SystemExit(f"{flag} must list files")
    return [Path(path) for path in parsed]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--traces", default="{}", help='JSON {"name": "<traces.jsonl>"}')
    parser.add_argument("--rollouts", default="{}", help='JSON {"name": "<raw rollout file>"}')
    parser.add_argument("--validation", default="{}", help='JSON {"name": "<traces.jsonl>"}')
    parser.add_argument(
        "--exclude", default="[]", help="JSON list of files whose questions to skip"
    )
    parser.add_argument(
        "--teacher", default="", help="the raw rollouts' teacher, recorded on traces"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = merge_sft_traces(
        _paths(args.traces, "--traces"),
        _paths(args.rollouts, "--rollouts"),
        _paths(args.validation, "--validation"),
        _files(args.exclude, "--exclude"),
        args.output_dir,
        teacher=args.teacher,
        seed=args.seed,
    )
    print(json.dumps({key: report[key] for key in ("train", "validation")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
