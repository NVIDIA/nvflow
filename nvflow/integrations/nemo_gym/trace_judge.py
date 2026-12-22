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
"""Optional Gym Arena adapter for blinded comparisons on an isolated analysis worker."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from nvflow.integrations.nemo_gym.trace_pairs import (
    DEFAULT_INPUT_CHARS,
    Attempt,
    sample_indices,
    visible_request,
)
from nvflow.integrations.nemo_gym.trace_prompts import FOCUSES, instructions
from nvflow.utils.trace_io import digest, judge_settings

WINNER = {"A>B": "left", "B>A": "right", "A=B": "tie"}
REVERSE = {"left": "right", "right": "left", "tie": "tie", "unranked": "unranked"}


def identity(config: dict) -> dict:
    """Fingerprint prompts and deployment without exposing credentials or URLs."""
    if config.get("judge") != "arena" and not config.get("ai_summary"):
        return {"provider": "offline"}
    url, model, _ = judge_settings()
    return {
        "provider": "arena" if "collections" in config else "synthesis",
        "deployment": digest([url, model]),
        "prompt_sha256": digest(instructions(config)),
    }


def _description(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 800 and bool(value.encode("utf-8"))


def _citations(item: dict, a: set[int], b: set[int]) -> dict:
    for key, visible in (("a_steps", a), ("b_steps", b)):
        cited = item[key]
        if (
            not isinstance(cited, list)
            or not 1 <= len(cited) <= 4
            or not all(type(i) is int and i in visible for i in cited)
            or len(set(cited)) != len(cited)
        ):
            raise ValueError("Invalid agent step citation")
    return {"left_steps": item["a_steps"], "right_steps": item["b_steps"]}


def _parse(raw: str, verdict: str | None, a: set[int], b: set[int], dimension: str) -> dict:
    item = json.loads(raw)
    if item == {"verdict": "insufficient_evidence"} and verdict is None:
        return {"status": "insufficient_evidence"}
    if item == {"verdict": "no_finding"} and verdict is None:
        return {"status": "no_finding"}
    fields = {"verdict", "a_steps", "b_steps", "divergence", "behavior", "test"}
    if dimension == "overall":
        fields.add("aspects")
    if (
        not isinstance(item, dict)
        or item.keys() != fields
        or not all(_description(item[k]) for k in ("divergence", "behavior", "test"))
    ):
        raise ValueError("Invalid comparison")
    if verdict is None and item["verdict"] == "unranked":
        preference = "unranked"
    elif verdict in WINNER and item["verdict"] == f"[[{verdict}]]":
        preference = WINNER[verdict]
    else:
        raise ValueError("Invalid preference")
    review = {
        "status": "complete",
        "preference": preference,
        **_citations(item, a, b),
        **{k: item[k] for k in ("divergence", "behavior", "test")},
    }
    if dimension == "overall":
        aspects = item["aspects"]
        if not isinstance(aspects, dict) or aspects.keys() != FOCUSES.keys():
            raise ValueError("Missing aspect")
        notes = {}
        for key, note in aspects.items():
            if note is None:
                continue
            if (
                not isinstance(note, dict)
                or note.keys() != {"observation", "a_steps", "b_steps"}
                or not _description(note["observation"])
            ):
                raise ValueError("Invalid aspect")
            notes[key] = {"observation": note["observation"], **_citations(note, a, b)}
        review["aspects"] = notes
    return review


def consensus(result: Any, left: set[int], right: set[int], dimension: str) -> dict:
    """A single Arena reward cannot distinguish ties, invalid replies or order bias."""
    try:
        first = _parse(result.judgement_gen_base, result.verdict_gen_base, left, right, dimension)
        second = _parse(result.judgement_base_gen, result.verdict_base_gen, right, left, dimension)
    except (ValueError, TypeError, RecursionError):
        return {"status": "invalid_response"}
    if first["status"] == second["status"] == "no_finding":
        return {"status": "no_finding"}
    if first["status"] != "complete" or second["status"] != "complete":
        return {"status": "insufficient_evidence"}
    if first["preference"] != REVERSE[second["preference"]]:
        return {"status": "order_conflict"}
    first["swapped_left_steps"] = second["right_steps"]
    first["swapped_right_steps"] = second["left_steps"]
    return first


def _transcript(row: dict) -> tuple[str, set[int]]:
    from nemo_gym.trajectory import transcript_to_atif

    response = row.get("response")
    if not isinstance(response, dict) or response.get("status") not in (None, "completed"):
        raise ValueError("Incomplete response")
    output = response.get("output")
    if (
        not isinstance(output, list)
        or not output
        or any(
            not isinstance(item, dict) or item.get("status") not in (None, "completed")
            for item in output
        )
    ):
        raise ValueError("Missing or incomplete output items")
    trace = transcript_to_atif(
        visible_request(row)["input"],
        output,
        session_id="pair",
        agent_name="anonymous",
        agent_version="1",
    )
    return _visible_steps(trace)


def _visible_steps(trace: Any) -> tuple[str, set[int]]:
    conversion = trace.extra["nemo_gym"]["conversion"]
    # Gym also marks observable refusals, malformed calls and changes to private
    # reasoning as partial. Excluding them would bias the sample against errors.
    reasons = set(conversion.get("reasons", []))
    usable = {
        "unparsable_arguments",
        "refusal",
        "encrypted_reasoning",
        "reasoning_summary_dropped",
        "joined_reasoning_segments",
        "empty_reasoning",
    }
    if conversion["open_tool_calls"] or not (
        conversion["status"] == "complete"
        or (conversion["status"] == "partial" and reasons and reasons <= usable)
    ):
        raise ValueError("Incomplete trace")
    events = []
    for step in trace.steps:
        if step.source != "agent":
            continue
        event = step.model_dump(
            mode="json",
            include={
                "step_id": True,
                "message": True,
                "tool_calls": {"__all__": {"tool_call_id", "function_name", "arguments"}},
                "observation": {"results": {"__all__": {"source_call_id", "content"}}},
            },
            exclude_none=True,
        )
        if (step.extra or {}).get("nemo_gym", {}).get("refusal"):
            event["refusal"] = True
        for call, visible in zip(step.tool_calls or [], event.get("tool_calls", []), strict=True):
            meta = (call.extra or {}).get("nemo_gym", {})
            if "raw_arguments" in meta:
                # Gym substitutes {} when the arguments were not a JSON object.
                visible.pop("arguments", None)
                visible["unparsable_arguments"] = meta["raw_arguments"]
        if event.get("message") or event.get("tool_calls") or event.get("refusal"):
            events.append(event)
    if not events:
        raise ValueError("No observable agent behavior")
    return json.dumps(events, ensure_ascii=False), {event["step_id"] for event in events}


def _arena(client: Any, model: str, template: Path) -> Any:
    from nemo_gym.client import ServerClient
    from nemo_gym.config import BaseServerConfig, ModelServerRef
    from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming
    from omegaconf import OmegaConf
    from resources_servers.arena_judge.app import ArenaJudgeConfig, ArenaJudgeServer

    class Endpoint(ServerClient):
        """Route Gym's two judge calls to one configured chat-completions endpoint."""

        async def post(self, server_name: str, url_path: str, **kwargs: Any) -> Any:
            if url_path != "/v1/chat/completions" or server_name != "judge":
                raise ValueError("Unexpected Gym endpoint")
            messages = kwargs["json"].model_dump(mode="json", exclude_unset=True)["messages"]
            return await client(model, messages)

    server = Endpoint(
        head_server_config=BaseServerConfig(host="127.0.0.1", port=0),
        global_config_dict=OmegaConf.create({}),
    )
    config = ArenaJudgeConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="",
        name="trace_arena",
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
        judge_chat_completions_create_params=NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[]
        ),
        judge_prompt_paths={"trace": str(template)},
        default_category="trace",
    )
    return ArenaJudgeServer(config=config, server_client=server)


def _compact_results(a: str, b: str, budget: int) -> tuple[str, str] | None:
    """Use the same preview size on both sides. Keep every action and citation ID."""
    if budget <= 0:
        return None
    left, right = json.loads(a), json.loads(b)
    results = [
        (result, result["content"])
        for step in (*left, *right)
        for result in step.get("observation", {}).get("results", [])
        if isinstance(result.get("content"), str)
    ]
    if not results:
        return None

    # Search the serialized pair, since JSON escaping can change the character count.
    low, high = 64, min(budget // 2, max(len(text) for _, text in results) // 2)
    best = None
    while low <= high:
        half = (low + high) // 2
        for result, text in results:
            if len(text) > 2 * half + 40:
                result["content"] = text[:half] + " …[excerpt]… " + text[-half:]
                result["omitted_chars"] = len(text) - 2 * half
            else:
                result["content"] = text
                result.pop("omitted_chars", None)
        first = json.dumps(left, ensure_ascii=False)
        second = json.dumps(right, ensure_ascii=False)
        if len(first) + len(second) <= budget:
            best = first, second
            low = half + 1
        else:
            high = half - 1
    return best


async def _review(server: Any, left: dict, right: dict, dimension: str, config: dict) -> dict:
    from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
    from nemo_gym.trajectory import AtifExportError
    from resources_servers.arena_judge.app import ArenaJudgeVerifyRequest

    try:
        a, ids_a = _transcript(left)
        b, ids_b = _transcript(right)
        question = json.dumps(visible_request(left), ensure_ascii=False)
    except (AtifExportError, ValueError, KeyError, TypeError, RecursionError):
        return {"status": "incomplete_trace"}
    original = len(a) + len(b) + len(question)
    budget = config.get("max_input_chars", DEFAULT_INPUT_CHARS)
    sizing = {"original_chars": original}
    if original > budget:
        compact = None
        if config.get("oversize_policy") == "compact_tool_results":
            compact = _compact_results(a, b, budget - len(question))
        if compact is None:
            return {"status": "input_too_large", **sizing}
        a, b = compact
    sizing["input_chars"] = len(a) + len(b) + len(question)
    sizing["excerpted"] = original > budget
    response = NeMoGymResponse(
        id="trace",
        created_at=0.0,
        model="anonymous",
        object="response",
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
        output=[
            {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": a, "annotations": []}],
            }
        ],
    )
    request = ArenaJudgeVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        response=response,
        question=question,
        baseline_answer=b,
    )
    try:
        result = await server.verify(request)
    except Exception:
        # Gym translates transport and model failures to runtime exceptions containing trace data.
        return {"status": "judge_error", **sizing}
    return {**consensus(result, ids_a, ids_b, dimension), **sizing}


async def compare(
    config: dict,
    tmp: Path,
    paths: dict[str, Path],
    pairs: list[tuple[Attempt, Attempt]],
    records: list[dict],
) -> None:
    import aiohttp

    url, model, key = judge_settings()
    template = tmp / (config.get("dimension", "overall") + ".yaml")
    # Gym formats both fields using str.format_map. Escape braces in user-defined criteria.
    template.write_text(
        json.dumps(
            {
                "system": instructions(config).replace("{", "{{").replace("}", "}}"),
                "user": "Task {question}\nA {answer_1}\nB {answer_2}",
            }
        )
    )
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:

        async def send(model_name: str, messages: list) -> Any:
            response = await session.post(
                url + "/chat/completions",
                allow_redirects=False,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model_name,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                },
            )
            if 300 <= response.status < 400:
                response.close()
                raise ValueError("Unexpected redirect")
            return response

        server = _arena(send, model, template)
        dimension = config.get("dimension", "overall")
        sample = sample_indices(pairs, config)
        width = config.get("concurrency", 1)

        async def evaluate(i: int) -> None:
            a, b = pairs[i]
            records[i]["reviews"][dimension] = await _review(
                server, a.read(paths[a.source]), b.read(paths[b.source]), dimension, config
            )

        for start in range(0, len(sample), width):
            await asyncio.gather(*(evaluate(i) for i in sample[start : start + width]))


def _validated_summary(content: str, examples: dict) -> dict:
    review = json.loads(content)
    if (
        not isinstance(review, dict)
        or review.keys() != {"overview", "findings"}
        or not _description(review["overview"])
        or not isinstance(review["findings"], list)
        or len(review["findings"]) > 5
    ):
        raise ValueError("Invalid summary")
    for item in review["findings"]:
        if (
            not isinstance(item, dict)
            or item.keys() != {"observation", "alternative", "experiment", "evidence"}
            or not all(_description(item[k]) for k in ("observation", "alternative", "experiment"))
        ):
            raise ValueError("Invalid finding")
        refs = item["evidence"]
        if (
            not isinstance(refs, list)
            or not 1 <= len(refs) <= 5
            or not all(isinstance(ref, str) and ref in examples for ref in refs)
            or len(set(refs)) != len(refs)
        ):
            raise ValueError("Invalid synthesis citations")
    return {"status": "complete", **review}


async def synthesize(config: dict, facts: dict, examples: dict) -> dict:
    import aiohttp

    if not examples:
        return {"status": "insufficient_evidence"}
    url, model, key = judge_settings()
    data = json.dumps({"counts": facts, "examples": examples}, ensure_ascii=False)
    if len(data) > 96_000:
        return {"status": "input_too_large"}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
            async with session.post(
                url + "/chat/completions",
                allow_redirects=False,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": instructions(config)},
                        {"role": "user", "content": data},
                    ],
                },
            ) as response:
                if response.status != 200:
                    return {"status": "judge_error"}
                payload = await response.json()
                return _validated_summary(payload["choices"][0]["message"]["content"], examples)
    except (
        aiohttp.ClientError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RecursionError,
    ):
        return {"status": "unavailable"}
