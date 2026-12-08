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
"""Regression coverage for the finance QA verdict and numeric-format contracts."""

import re
from pathlib import Path

import pytest
import yaml
from nvfinance.utils.evaluation.finance_qa_scoring import answer_format_compliance, terminal_rating


@pytest.mark.parametrize(
    ("text", "status", "rating", "issues"),
    [
        ("[[0]]", "completed", 0, []),
        ("My rating is [[1]].", "completed", 1, []),
        ("No corrections needed. My rating is [[2]].", "completed", 2, []),
        ("An example says [[2]].\n\n[[0]]", "completed", 0, []),
        ("The reference is [[2]], but no grade follows.", "completed", None, ["no_verdict"]),
        ("The answer cannot receive [[2]].", "completed", None, ["no_verdict"]),
        ("[[0]] or [[2]]", "completed", None, ["conflicting_verdicts"]),
        ("[[3]]", "completed", None, ["no_verdict"]),
        ("My rating is [[2]].\n2", "completed", 2, []),
        ("[[1]]\n0", "completed", None, ["conflicting_verdicts"]),
        ("2", "completed", None, ["no_verdict"]),
        ("[[2]]", "incomplete", None, ["truncated_judge_output"]),
        ("", "completed", None, ["unparseable_judge_output"]),
    ],
)
def test_terminal_verdict(text, status, rating, issues):
    assert terminal_rating(text, status) == (rating, issues)


@pytest.mark.parametrize(
    ("expected", "answer", "complies"),
    [
        ("700", "The profit is $700.", False),
        ("700", "900", True),  # A wrong answer can satisfy the presentation requirement.
        ("10", "1e1", True),
        ("-1200.5", "-1,200.5", True),
        ("700", "**700**", False),
        ("False", "True", True),
        ("False", "False because the checksum fails.", False),
    ],
)
def test_format_is_independent_of_value(expected, answer, complies):
    assert (
        answer_format_compliance("Question\nReturn the final number only.", expected, answer)
        is complies
    )
    assert answer_format_compliance("Question", expected, answer) is None


def test_qa_configuration_preserves_policy_question_and_scopes_verifier():
    base = Path(__file__).resolve().parents[1] / "workflows/eval/base.yaml"
    benchmarks = yaml.safe_load(base.read_text())["benchmarks"]
    for name in ("secque", "financebench"):
        cfg = benchmarks[name]["gym"]["equivalence_llm_judge"]["resources_servers"][
            "equivalence_llm_judge"
        ]
        assert cfg["entrypoint"] == "finance_qa_verifier.py"
        assert cfg["partial_reward"] == 0
        question = "Use the closing price.\nRound the amount to two decimals."
        pattern = re.compile(cfg["question_extract_regex"], re.MULTILINE | re.DOTALL)
        assert pattern.search(question) is None
        assert pattern.search(question + "\nReturn the final number only.").group(1) == question
    assert "finance_sec_search_resources_server" in benchmarks["fabv1"]["gym"]


def test_native_verifier_keeps_partial_distinct_from_a_missing_verdict(monkeypatch, tmp_path):
    """Run in the Gym worker environment as well as the lightweight NVFlow lane."""
    import asyncio
    from unittest.mock import MagicMock

    gym = pytest.importorskip("resources_servers.equivalence_llm_judge.app")
    from nemo_gym.server_utils import ServerClient

    verifier = pytest.importorskip("resources_servers.equivalence_llm_judge.finance_qa_verifier")

    template = tmp_path / "judge.txt"
    template.write_text("{question}\n{expected_answer}\n{generated_answer}")
    config = verifier.FinanceQAConfig(
        name="qa",
        entrypoint="finance_qa_verifier.py",
        host="127.0.0.1",
        port=8001,
        judge_model_server={"type": "responses_api_models", "name": "judge"},
        judge_responses_create_params={"input": []},
        judge_prompt_template_fpath=str(template),
        judge_equal_label="[[2]]",
        judge_not_equal_label="[[0]]",
        partial_reward=0.5,
        question_extract_regex=r"\A(.*\S)\s*\nReturn the final number only\.\s*\Z",
    )
    server = verifier.FinanceQAVerifier(config=config, server_client=MagicMock(spec=ServerClient))

    def response(text: str) -> dict:
        return {
            "id": "response",
            "object": "response",
            "created_at": 0,
            "model": "test",
            "status": "completed",
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
        }

    body = gym.LLMJudgeVerifyRequest.model_validate(
        {
            "expected_answer": "7",
            "response": response("The answer is 6."),
            "responses_create_params": {
                "input": [{"role": "user", "content": "How much?\nReturn the final number only."}]
            },
        }
    )
    replies = iter(["My rating is [[1]].", "No rating.", "[[0]]"])

    async def judge(_client, *, json, **kwargs):
        assert json.input[-1].content == "How much?\n7\nThe answer is 6."
        return gym.NeMoGymResponse.model_validate(response(next(replies)))

    monkeypatch.setattr(gym, "call_judge", judge)

    async def check():
        partial, missing, wrong = [await server.verify(body) for _ in range(3)]
        assert (partial.reward, partial.judge_rating, partial.answer_format_compliant) == (
            0.5,
            1,
            False,
        )
        assert partial.judge_evaluations[0].verdict_label == "[[1]]"
        assert (missing.reward, missing.judge_rating) == (0, None)
        assert (wrong.reward, wrong.judge_rating) == (0, 0)
        metrics = server.compute_metrics([[r.model_dump() for r in (partial, missing, wrong)]])
        assert metrics["judgement_parsing_issue_rate/no_verdict"] == pytest.approx(1 / 3)
        assert metrics["finance_qa/partial_count"] == 1
        assert metrics["finance_qa/format_checked_count"] == 3

    asyncio.run(check())
