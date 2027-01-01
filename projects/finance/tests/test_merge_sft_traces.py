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

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from nvfinance.stages.sft.merge_sft_traces import MergeSFTTracesStage
from nvfinance.utils.sft.merge_sft_traces import (
    asks_after,
    first_person,
    intake_record,
    introductions,
    merge_sft_traces,
    rollout_trace,
)

from nvflow.execution import PlanningContext, TargetBinding
from nvflow.project import ProjectResolver

PROMPT = "You should answer all questions as if the current date is April 07, 2025.\n\nQuestion: {}"
SUBMIT_TOOL = {"type": "function", "name": "submit_final_result", "parameters": {"type": "object"}}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Kimi should verify.", "I should verify."),
        ("Then Kimi has the answer", "Then I have the answer"),
        ("Kimi doesn’t need more", "I don’t need more"),
        ("Kimi is unsure", "I am unsure"),
        ("Kimi can't tell", "I can't tell"),
        ("Kimi's best read stands", "Nemotron's best read stands"),
        ("Kimi already has it", "Nemotron already has it"),
        ("As Kimi with cutoff", "As Nemotron with cutoff"),
        ("Kimi, the agent", "Nemotron, the agent"),
        ("The question for Kimi is hard", "The question for Nemotron is hard"),
        ("Search for\n\nKimi should verify.", "Search for\n\nI should verify."),
        ("Kimiko stays", "Kimiko stays"),
    ],
)
def test_the_teacher_name_becomes_first_person_only_where_the_grammar_is_certain(
    text: str, expected: str
) -> None:
    counts: Counter[str] = Counter()
    named: list[str] = []

    assert first_person(text, counts, named) == expected
    assert len(named) == counts["Nemotron"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("But I'm ChatGPT can still submit.", "But I'm Nemotron can still submit."),
        (
            "I’m Kimi, an AI assistant developed by Moonshot AI (月之暗面). I can't tell.",
            "I’m Nemotron, an AI assistant developed by NVIDIA. I can't tell.",
        ),
        ("I am an AI assistant created by OpenAI.", "I am an AI assistant created by NVIDIA."),
        ("I am GPT-4.5. Next.", "I am Nemotron. Next."),
        ("I'm an assistant built by Metaverse Inc.", "I'm an assistant built by Metaverse Inc."),
        ("I'm an assistant, not a lawyer.", "I'm an assistant, not a lawyer."),
        ("As Claude Nielsen said, it was developed by OpenAI.", None),
        ("Competition from DeepSeek's R1 grew.", None),
    ],
)
def test_a_model_introducing_itself_becomes_nemotron_made_by_nvidia(
    text: str, expected: str | None
) -> None:
    counts: Counter[str] = Counter()
    introduced: list[str] = []

    assert introductions(text, counts, introduced) == (expected or text)
    assert len(introduced) == (expected not in (None, text))


def _trace(
    uuid: str,
    question: str,
    *,
    search: str = "Kimi should search.",
    output: str = "Acme Corp results",
    review: str = "Kimi has enough.",
    answer: str = "$5 million",
    fetch: str = "",
    searches: int = 1,
    **fields: Any,
) -> dict[str, Any]:
    function = (
        {"name": "parse_html_page", "arguments": {"url": fetch}}
        if fetch
        else {"name": "edgar_search", "arguments": {"search_query": "rev"}}
    )
    turns: list[dict[str, Any]] = []
    for index in range(searches):
        call_id = "c1" if index == 0 else f"c1-{index + 1}"
        turns += [
            {
                "role": "assistant",
                "content": f"<think>\n{search}\n</think>",
                "tool_calls": [{"type": "function", "id": call_id, "function": function}],
            },
            {"role": "tool", "content": output, "tool_call_id": call_id},
        ]
    return {
        "messages": [
            {"role": "user", "content": PROMPT.format(question)},
            *turns,
            {
                "role": "assistant",
                "content": f"<think>\n{review}\n</think>",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c2",
                        "function": {
                            "name": "submit_final_result",
                            "arguments": {"final_result": answer},
                        },
                    }
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "edgar_search"}}],
        "uuid": uuid,
        "question": question,
        "expected_answer": "$5 million",
        "current_date": "April 07, 2025",
        "source": "sft",
        "question_type": None,
        "dataset": "web_off",
        "teacher": "kimi-k3.1-pro",
        "rollout_index": 0,
        "tool_calls": 2,
        "output_tokens": 10,
        "opened_later_filing": False,
        "opened_web_without_web_search": False,
        "solved": 1,
        "rollouts": 1,
        **fields,
    }


def test_a_trace_becomes_an_intake_record_with_only_its_reasoning_renamed() -> None:
    trace = _trace("u1", "What was revenue?", output="Kimi Corp results")
    trace["messages"][0]["content"] += " Kimi"
    counts: Counter[str] = Counter()
    record = intake_record(trace, counts, [], [])

    prompt, search, result, submit = record["messages"]
    assert prompt == {"role": "user", "content": PROMPT.format("What was revenue?") + " Kimi"}
    assert search == {
        "role": "assistant",
        "content": None,
        "reasoning_content": "I should search.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "edgar_search", "arguments": '{"search_query": "rev"}'},
            }
        ],
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "edgar_search",
        "content": "Kimi Corp results",
    }
    assert submit["reasoning_content"] == "I have enough."
    assert record["tools"] == [{"type": "function", "function": {"name": "edgar_search"}}]
    assert record["metadata"] == {
        "uuid": "u1",
        "question": "What was revenue?",
        "expected_answer": "$5 million",
        "as_of_date": "2025-04-07",
        "question_type": None,
        "source": "sft",
        "dataset": "web_off",
        "teacher": "kimi-k3.1-pro",
        "rollout_index": 0,
        "tool_calls": 2,
        "output_tokens": 10,
        "opened_later_filing": False,
        "opened_web_without_web_search": False,
        "teacher_solved": 1,
        "teacher_rollouts": 1,
    }


LATER = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000123/b.htm"


def _raw(
    case_id: str, question: str, *, ending: str = "submission", opened: str = ""
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if opened:
        output += [
            {
                "type": "function_call",
                "name": "parse_html_page",
                "call_id": "p1",
                "arguments": json.dumps({"url": opened}),
            },
            {"type": "function_call_output", "call_id": "p1", "output": "page"},
        ]
    output.append(
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Kimi will answer."}]}
    )
    if ending == "submission":
        output.append(
            {
                "type": "function_call",
                "name": "submit_final_result",
                "call_id": "c1",
                "arguments": json.dumps({"final_result": "$5 million"}),
            }
        )
    elif ending == "text":
        output.append(
            {"type": "message", "content": [{"type": "output_text", "text": "It was $5 million."}]}
        )
    return {
        "case_id": case_id,
        "question": question,
        "preferred_answer": "$5 million",
        "question_type": "Numerical_Reasoning",
        "_pool": "fresh",
        "responses_create_params": {
            "input": [{"role": "user", "content": PROMPT.format(question)}],
            "tools": [SUBMIT_TOOL],
        },
        "rollout": {"output": output, "usage": {"output_tokens": 7}},
    }


def test_a_raw_rollout_converts_as_select_traces_converts_it() -> None:
    trace = rollout_trace(_raw("abc", "What was revenue?"), "vals_noweb", "kimi-k3.1-pro")

    assert trace is not None
    assert [message["role"] for message in trace["messages"]] == ["user", "assistant"]
    assert trace["messages"][1]["content"] == "<think>\nKimi will answer.\n</think>"
    assert trace["messages"][1]["tool_calls"][0]["function"]["name"] == "submit_final_result"
    assert trace["tools"] == [
        {
            "type": "function",
            "function": {"name": "submit_final_result", "parameters": {"type": "object"}},
        }
    ]
    assert {key: trace[key] for key in ("uuid", "expected_answer", "current_date", "source")} == {
        "uuid": "abc",
        "expected_answer": "$5 million",
        "current_date": "April 07, 2025",
        "source": "fresh",
    }
    assert (trace["dataset"], trace["teacher"], trace["output_tokens"]) == (
        "vals_noweb",
        "kimi-k3.1-pro",
        7,
    )
    assert rollout_trace(_raw("x", "q", ending="none"), "vals_noweb", "kimi-k3.1-pro") is None
    texted = rollout_trace(_raw("y", "q", ending="text"), "vals_noweb", "kimi-k3.1-pro")
    assert texted is not None
    assert texted["messages"][-1] == {
        "role": "assistant",
        "content": "<think>\nKimi will answer.\n</think>\n\nIt was $5 million.",
    }


@pytest.mark.parametrize(
    ("question", "later"),
    [
        ("Which Form 4 was filed July 3, 2025?", True),
        ("What was revenue in June 2025?", True),
        ("Which options were granted on 02/03/2026?", True),
        ("What did the second quarter of 2025 show?", True),
        ("What did Q1 2025 show?", False),
        ("What does the 2026 proxy statement say?", True),
        ("What is fiscal 2026 guidance?", True),
        ("Which notes are due 2031?", False),
        ("What happened on June 26, 2023?", False),
        ("What was revenue in April 2025?", False),
    ],
)
def test_a_question_asks_after_its_date_only_by_naming_a_later_date(
    question: str, later: bool
) -> None:
    assert asks_after(question, date(2025, 4, 7)) is later


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _merge(
    tmp_path: Path, seed: int = 7, min_submitted: float = 0.8
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ours = _write(tmp_path / "ours.jsonl", [_trace("o1", "Q1?"), _trace("o2", "Q2?")])
    held_out = _write(tmp_path / "held_out.jsonl", [_trace("h3", "Q3?")])
    excluded = _write(tmp_path / "rl.jsonl", [{"question": "Q4?"}, {"problem": None}])
    vals_noweb = _write(
        tmp_path / "vals_noweb.jsonl",
        [
            _raw("s1", " q1? "),
            _raw("s3", "Q3?"),
            _raw("s4", "Q4?"),
            _raw("s5", "Q5?", ending="none"),
            _raw("s6", "Q6?"),
            _raw("s7", "Q7?"),
            _raw("s8", "Q8?", ending="text"),
            _raw("s9", "Which Form 4 was filed July 3, 2025?"),
            _raw("s10", "Q10?", opened=LATER),
        ],
    )
    output = tmp_path / f"out-{seed}"
    report = merge_sft_traces(
        {"web_off": ours},
        {"vals_noweb": vals_noweb},
        {"held_out": held_out},
        [excluded],
        output,
        teacher="kimi-k3.1-pro",
        seed=seed,
        min_submitted=min_submitted,
    )
    assert not (output / "train.unshuffled.jsonl").exists()
    train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    return report, train


def test_the_merge_keeps_each_question_once_and_out_of_validation(tmp_path: Path) -> None:
    report, train = _merge(tmp_path)

    assert sorted(record["metadata"]["uuid"] for record in train) == [
        "o1",
        "o2",
        "s6",
        "s7",
        "s8",
    ]
    assert (report["train"], report["validation"], report["excluded_questions"]) == (5, 1, 1)
    assert report["train_ending_with_the_submission"] == {"traces": 4, "share": 0.8}
    assert report["by_dataset"] == {
        "held_out": {"validation": 1},
        "web_off": {"records": 2, "train": 2},
        "vals_noweb": {
            "records": 9,
            "a question an earlier set has": 1,
            "a validation or excluded question": 2,
            "never answered": 1,
            "asks about a date after its as-of date": 1,
            "opened a filing dated after its as-of date": 1,
            "train": 3,
        },
    }
    [texted] = [record for record in train if record["metadata"]["uuid"] == "s8"]
    assert texted["messages"][-1] == {
        "role": "assistant",
        "content": "It was $5 million.",
        "reasoning_content": "I will answer.",
    }
    validation = json.loads((tmp_path / "out-7" / "validation.jsonl").read_text())
    assert validation["messages"][1]["reasoning_content"] == "I should search."
    assert report["teacher_name"] == {
        "I, before a modal verb": 6,
        "I, before a listed verb": 3,
    }
    assert report["named_nemotron"] == []
    assert report["self_introductions"] == []


def test_the_merge_drops_chinese_labs_other_scripts_and_hedging_for_the_grader(
    tmp_path: Path,
) -> None:
    grader = "The evaluator may expect 8.0m."
    hedge = "Strictly speaking, 0 shares."
    web_off = _write(
        tmp_path / "web_off.jsonl",
        [
            _trace("lab", "Q1?", output="Competition from DeepSeek's R1 grew."),
            _trace("script", "Q2?", search="Licensing is not permanent保障."),
            _trace("quoted", "Q3?", output="Toyota (トヨタ) filed."),
            _trace("hedged", "Q4?", review=grader, answer=hedge),
            _trace("talk", "Q5?", review=grader, answer="0 shares."),
            _trace("strict", "Q6?", answer=hedge),
            _trace("named", "Q7?", review="But I'm ChatGPT can still submit."),
            _trace("held", "Q8?"),
            _trace("versioned", "Q9?", output="Qwen2.5 trails GLM-4V."),
            _trace("glm", "Q10?", output="GLM-4v leads."),
            _trace("ernie", "Q11?", output="Ernie Bot leads."),
            _trace("caps", "Q12?", output="KIMI leads."),
            _trace("deepseek", "Q13?", output="Deepseek leads."),
            _trace("kimiko", "Q14?", output="KIMIKO Holdings filed."),
        ],
    )
    web_on = _write(tmp_path / "web_on.jsonl", [_trace("again", "Q2?")])
    held_out = _write(tmp_path / "held_out.jsonl", [_trace("h8", "Q8?", output="Moonshot AI news")])

    report = merge_sft_traces(
        {"web_off": web_off, "web_on": web_on},
        {},
        {"held_out": held_out},
        [],
        tmp_path / "out",
        teacher="",
        seed=1,
    )

    lines = (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    train = {record["metadata"]["uuid"]: record for record in map(json.loads, lines)}
    assert sorted(train) == ["again", "kimiko", "named", "quoted", "strict", "talk"]
    assert report["validation"] == 0
    assert report["by_dataset"] == {
        "held_out": {"names a Chinese AI lab or model": 1},
        "web_off": {
            "records": 14,
            "names a Chinese AI lab or model": 6,
            "Chinese, Japanese or Korean characters in the teacher's text": 1,
            "hedges its answer for the grader": 1,
            "a validation or excluded question": 1,
            "train": 5,
        },
        "web_on": {"records": 1, "train": 1},
    }
    assert (
        train["named"]["messages"][-1]["reasoning_content"] == "But I'm Nemotron can still submit."
    )
    assert report["self_introductions"] == ["I'm Nemotron can still submit"]
    assert report["teacher_name"] == {
        "I, before a modal verb": 6,
        "I, before a listed verb": 4,
        "Nemotron, where the teacher introduces itself": 1,
    }


def test_the_merge_drops_memory_answers_proxy_fetches_and_search_loops(tmp_path: Path) -> None:
    budget = "Time budget exhausted (1951s / 1800s). No further tool calls will be executed."
    web_off = _write(
        tmp_path / "web_off.jsonl",
        [
            _trace("memory", "Q1?", output=budget, review="I'll recall the figure from memory."),
            _trace("rushed", "Q2?", output=budget),
            _trace("proxy", "Q3?", fetch="https://r.jina.ai/https://seekingalpha.com/article/1"),
            _trace("wayback", "Q4?", fetch="https://web.archive.org/web/2022/https://example.com"),
            _trace("loop", "Q5?", searches=60),
            _trace("long", "Q6?", searches=59),
            _trace("engine", "Q7?", fetch="https://www.google.com/search?q=acme+revenue"),
            _trace("site", "Q8?", fetch="https://www.macrotrends.net/stocks/charts/acme/revenue"),
            _trace("quote", "Q10?", fetch="https://www.google.com/finance/quote/ACME:NASDAQ"),
            _trace("redirect", "Q11?", fetch="https://www.google.com/url?q=https://example.com/a"),
            _trace("mojeek", "Q12?", fetch="https://www.mojeek.com/search?q=acme+revenue"),
            _trace("news", "Q14?", fetch="https://www.bing.com/news/search?q=acme"),
            _trace("cited", "Q13?", answer="$5 million, as https://r.jina.ai/https://x.com says"),
            _trace(
                "web_on",
                "Q9?",
                fetch="https://www.bing.com/search?q=acme",
                tools=[{"type": "function", "function": {"name": "web_search"}}],
            ),
        ],
    )

    report = merge_sft_traces(
        {"web_off": web_off}, {}, {}, [], tmp_path / "out", teacher="", seed=1
    )

    lines = (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    assert sorted(json.loads(line)["metadata"]["uuid"] for line in lines) == [
        "cited",
        "long",
        "quote",
        "redirect",
        "rushed",
        "site",
        "wayback",
        "web_on",
    ]
    assert report["by_dataset"]["web_off"] == {
        "records": 14,
        "answers from memory after the time budget ran out": 1,
        "fetches pages through a proxy": 1,
        "60 or more tool calls": 1,
        "searches the web without the web_search tool": 3,
        "train": 8,
    }


def test_a_self_introduction_in_an_answer_is_rewritten_in_its_arguments() -> None:
    answer = "I am an AI assistant developed by OpenAI. Revenue was $5 million."
    record = intake_record(_trace("u1", "What was revenue?", answer=answer), Counter(), [], [])

    arguments = json.loads(record["messages"][-1]["tool_calls"][0]["function"]["arguments"])
    assert arguments == {
        "final_result": "I am an AI assistant developed by NVIDIA. Revenue was $5 million."
    }


def test_the_merge_fails_when_too_few_traces_end_with_the_submission(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="80.0% of the training traces end with the submission"):
        _merge(tmp_path, min_submitted=0.9)
    assert not (tmp_path / "out-7" / "train.unshuffled.jsonl").exists()


def test_a_trace_whose_arguments_are_not_an_object_fails_the_merge() -> None:
    trace = _trace("u1", "What was revenue?")
    trace["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"search_query": "rev"}'

    with pytest.raises(SystemExit, match="aren't a JSON object"):
        intake_record(trace, Counter(), [], [])


def test_sets_sharing_a_name_fail_the_merge(tmp_path: Path) -> None:
    ours = _write(tmp_path / "ours.jsonl", [_trace("o1", "Q1?")])

    with pytest.raises(SystemExit, match="web_off names more than one"):
        merge_sft_traces(
            {"web_off": ours}, {}, {"web_off": ours}, [], tmp_path / "out", teacher="", seed=1
        )


def test_the_merge_fails_when_no_training_trace_is_left(tmp_path: Path) -> None:
    dropped = _write(tmp_path / "web_off.jsonl", [_trace("lab", "Q1?", output="Kimi K2 leads.")])

    with pytest.raises(SystemExit, match="no training trace is left"):
        merge_sft_traces({"web_off": dropped}, {}, {}, [], tmp_path / "out", teacher="", seed=1)
    assert not (tmp_path / "out" / "train.unshuffled.jsonl").exists()


def test_a_trace_without_tools_fails_the_merge(tmp_path: Path) -> None:
    stale = _write(tmp_path / "stale.jsonl", [_trace("o1", "Q1?", tools=[])])
    rollout = _raw("s1", "Q1?")
    rollout["responses_create_params"]["tools"] = []
    bare = _write(tmp_path / "bare.jsonl", [rollout])

    with pytest.raises(SystemExit, match="rerun select_traces"):
        merge_sft_traces({"web_off": stale}, {}, {}, [], tmp_path / "out", teacher="", seed=1)
    with pytest.raises(SystemExit, match="a rollout's request lists no tools"):
        merge_sft_traces({}, {"vals_noweb": bare}, {}, [], tmp_path / "out", teacher="", seed=1)


def test_the_shuffle_repeats_with_its_seed(tmp_path: Path) -> None:
    (tmp_path / "again").mkdir()
    _, first = _merge(tmp_path, seed=3)
    _, again = _merge(tmp_path / "again", seed=3)

    assert [record["metadata"]["uuid"] for record in first] == [
        record["metadata"]["uuid"] for record in again
    ]


CONFIG = {
    "output_dir": "/out/sft",
    "traces": {"web_off": "/teacher/web_off/traces.jsonl"},
    "rollouts": {"vals_noweb": "/vals_noweb/sft.jsonl"},
    "validation": {"held_out": "/teacher/held_out/traces.jsonl"},
    "exclude": ["/rl/web_on.jsonl"],
    "teacher": "kimi-k3.1-pro",
    "seed": 7,
}


def _context(config: dict[str, Any]) -> PlanningContext:
    return PlanningContext(
        stage="sft_data",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test"),
        expname="sft_data",
        run_after=(),
        project_context=ProjectResolver().resolve_reference("finance"),
    )


def test_the_stage_merges_in_one_job() -> None:
    MergeSFTTracesStage().validate_config(CONFIG)
    [task] = MergeSFTTracesStage().plan(_context(CONFIG)).tasks

    command = task.commands[0].command
    assert "nvfinance.utils.sft.merge_sft_traces" in command
    assert '{"web_off": "/teacher/web_off/traces.jsonl"}' in command
    assert '{"vals_noweb": "/vals_noweb/sft.jsonl"}' in command
    assert '["/rl/web_on.jsonl"]' in command
    assert "--seed 7" in command
    assert task.commands[0].container == "nvflow"
    assert {output.path for output in task.outputs} == {
        "/out/sft/train.jsonl",
        "/out/sft/validation.jsonl",
        "/out/sft/report.json",
    }


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**CONFIG, "sources": {}}, "unknown merge_sft_traces stage option"),
        ({**CONFIG, "traces": ["/teacher/web_off/traces.jsonl"]}, "traces"),
        ({**CONFIG, "validation": {"held_out": ""}}, "validation"),
        ({**CONFIG, "traces": {}, "rollouts": {}}, "at least one training set"),
        ({**CONFIG, "exclude": "/rl/web_on.jsonl"}, "exclude"),
        ({**CONFIG, "teacher": ""}, "teacher"),
        ({**CONFIG, "seed": True}, "seed"),
        ({key: value for key, value in CONFIG.items() if key != "output_dir"}, "output_dir"),
    ],
)
def test_stage_config_fails_closed(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MergeSFTTracesStage().validate_config(config)
