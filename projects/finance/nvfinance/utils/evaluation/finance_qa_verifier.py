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
"""Finance QA's three-level rubric, using the Gym equivalence judge's normal model call."""

from collections import Counter
from typing import Any

from nemo_gym.server_utils import is_nemo_gym_fastapi_entrypoint
from pydantic import Field, SerializerFunctionWrapHandler, model_serializer
from resources_servers.equivalence_llm_judge import app as gym
from resources_servers.equivalence_llm_judge.finance_qa_scoring import (
    answer_format_compliance,
    terminal_rating,
)


class FinanceQAConfig(gym.LLMJudgeResourcesServerConfig):
    partial_reward: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)


class FinanceQAResponse(gym.LLMJudgeVerifyResponse):
    judge_rating: int | None
    answer_format_compliant: bool | None

    @model_serializer(mode="wrap")
    def _keep_parsing_diagnostics(self, handler: SerializerFunctionWrapHandler) -> dict:
        data = handler(self)
        # Gym aggregates older rows without this field by running its binary parser again.
        for evaluation in data.get("judge_evaluations", []):
            evaluation.setdefault("judgement_parsing_issues", [])
        return data


class FinanceQAVerifier(gym.LLMJudgeResourcesServer):
    config: FinanceQAConfig

    async def _generate_judge_evaluation(
        self, *, question: str, expected_answer: str, generated_answer: str
    ) -> tuple[bool, gym.JudgeEvaluation]:
        _, evaluation = await super()._generate_judge_evaluation(
            question=question, expected_answer=expected_answer, generated_answer=generated_answer
        )
        response = evaluation.response
        if response is None:
            return False, evaluation
        last = response.output[-1] if response.output else None
        content = getattr(last, "content", None)
        text = (
            getattr(content[-1], "text", "")
            if getattr(last, "type", None) == "message" and content
            else ""
        )
        rating, issues = terminal_rating(text, response.status)
        evaluation.verdict_label = f"[[{rating}]]" if rating is not None else None
        evaluation.judgement_parsing_issues = issues
        return rating == 2, evaluation

    async def verify(self, body: gym.LLMJudgeVerifyRequest) -> FinanceQAResponse:
        result = await super().verify(body)
        primary = result.judge_evaluations[0].verdict_label if result.judge_evaluations else None
        rating = {"[[0]]": 0, "[[1]]": 1, "[[2]]": 2}.get(primary or "")
        if rating == 1:
            result.reward = max(result.reward, self.config.partial_reward)
        question = gym._extract_question_text(body.responses_create_params, None)
        answer = gym._extract_last_assistant_text(body, None)
        return FinanceQAResponse(
            **result.model_dump(exclude={"judge_rating", "answer_format_compliant"}),
            judge_rating=rating,
            answer_format_compliant=answer_format_compliance(
                question, result.expected_answer, answer
            ),
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        metrics = super().compute_metrics(tasks)
        ratings: Counter[int] = Counter()
        formats: list[bool] = []
        for repeats in tasks:
            for row in repeats:
                if row.get("judge_rating") is not None:
                    ratings[row["judge_rating"]] += 1
                if row.get("answer_format_compliant") is not None:
                    formats.append(row["answer_format_compliant"])
        if ratings:
            for rating, label in enumerate(("incorrect", "partial", "correct")):
                metrics[f"finance_qa/{label}_count"] = ratings[rating]
        if formats:
            metrics["finance_qa/format_checked_count"] = len(formats)
            metrics["finance_qa/format_compliance_rate"] = sum(formats) / len(formats)
        return metrics


if __name__ == "__main__":
    FinanceQAVerifier.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = FinanceQAVerifier.run_webserver()
