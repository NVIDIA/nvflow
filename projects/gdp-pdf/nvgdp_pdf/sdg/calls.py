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

"""One model call per folder: the rendered prompt, the request, the response and the parsed result are saved,
and a call that finished is never made again.

A model is named by its role in configs/sdg.yaml (`models.runtimes`): `author` writes, `checker` verifies
criteria against their pages, `judge` grades. A call that got no answer (refused, dropped, or its job ended
first) is sent again when its stage runs again; an answer that came back unusable is not requested twice.
"""

import fcntl
import json
import os
import re
import time
from pathlib import Path

import yaml

from .client import ModelClient, parse_json
from .storage import atomic_json, digest


def pace(transport):
    """Share a request-start cadence across a run's workers through one small file on shared storage."""
    if not transport.get("rate_file"):
        return
    path = Path(transport["rate_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    # Binary, unbuffered updates keep the cursor and the truncation on the same descriptor.
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+b", buffering=0) as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        saved = file.read().strip(b"\x00 \t\r\n")
        now = time.time()
        slot = max(now, float(saved) if saved else now)
        file.seek(0)
        file.write(str(slot + transport.get("interval_seconds", 1.0)).encode())
        file.truncate()
        fcntl.flock(file, fcntl.LOCK_UN)
    time.sleep(max(0, slot - time.time()))


def call(config, stage, value, images=()):
    """Send the prompt file `stage` with `value` as JSON and the page images; return the parsed JSON reply."""
    prompts = Path(config["prompts"])
    template = yaml.safe_load((prompts / stage).read_text())
    content = [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]
    # One HTTP attempt unless the runtime names transport_attempts (an endpoint that drops connections):
    # only transport failures are retried, never a completed answer.
    runtime = dict(config["runtime"], max_attempts=config["runtime"].get("transport_attempts", 1))
    runtime["api_base"] = os.path.expandvars(runtime["api_base"])
    # The call is named by what determines its answer, not by its endpoint or transport settings: a stage
    # resumed on another node, or with another timeout, reads its saved answers.
    kept = ("model", "model_revision", "max_image_dimension")
    identity = {
        "stage": stage,
        "template": template,
        "value": value,
        "images": [str(p) for p in images],
        "runtime": {k: runtime[k] for k in kept if k in runtime},
        "sampling": config["sampling"],
    }
    image_pages = [int(Path(p).stem) for p in images]
    if image_pages:
        identity["pdf_page_labels"] = image_pages
    root = Path(config["output_dir"]) / "calls" / digest(identity)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists():
        return json.loads((root / "result.json").read_text())
    # An answer is never requested twice: one that came back unusable (cut off, not JSON) stays the
    # call's result. A call that got no answer (refused, dropped, or its job ended) is sent again when
    # the stage is rerun.
    if (root / "response.json").exists():
        raise RuntimeError(f"The saved answer was unusable; it is not requested again: {root}")
    atomic_json(root / "request.json", {**identity, "runtime": runtime})
    atomic_json(root / "started.json", {"time": time.time()})
    try:
        with (root / "transport.jsonl").open("a") as log:
            client = ModelClient(runtime, prompts, log, None)
            try:
                urls = [client.image_url(Path(p)) for p in images]
                # An endpoint may cap the request size. The images are not shrunk to fit: the document
                # fails here and is left for a runtime without the cap, so every author sees full pages.
                limit = runtime.get("max_request_bytes")
                if limit and sum(map(len, urls)) > limit:
                    raise ValueError(
                        f"{len(urls)} page images exceed {limit} request bytes at full resolution"
                    )
                for index, url in enumerate(urls):
                    if image_pages:
                        content.append(
                            {
                                "type": "text",
                                "text": f"PDF page {image_pages[index]} "
                                "(1-based file position; printed page labels may differ):",
                            }
                        )
                    content.append({"type": "image_url", "image_url": {"url": url}})
                messages = (
                    [{"role": "system", "content": template["system"]}]
                    if "system" in template
                    else []
                )
                if "user" in template:
                    content.insert(0, {"type": "text", "text": template["user"]})
                messages.append({"role": "user", "content": content})
                payload = {"model": runtime["model"], "messages": messages, **config["sampling"]}
                # Pacing is operational, not part of the request: changing it keeps saved responses valid.
                atomic_json(root / "transport-policy.json", config.get("transport", {}))
                pace(config.get("transport", {}))
                response, elapsed = client.post(payload, digest(payload))
            finally:
                client.close()
        atomic_json(root / "response.json", response)
        atomic_json(root / "completion.json", {"seconds": elapsed, "usage": response.get("usage")})
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("Incomplete model output")
        answer = choice["message"].get("content")
        if not answer:  # a streamed reply can hold reasoning only
            raise ValueError("Model returned an empty response")
        result = parse_json(answer)
        atomic_json(root / "result.json", result)
        return result
    except Exception as error:
        atomic_json(root / "error.json", {"error": str(error)})
        error.no_answer = not (root / "response.json").exists()  # see storage.no_answer
        raise


def api_config(config, output, model="checker"):
    """The call settings of one role. The checker's calls from every worker share one request-start cadence."""
    transport = {}
    if model == "checker":
        transport = {
            "rate_file": str(Path(config["cache_dir"]) / "api-rate/checker.json"),
            "interval_seconds": config.get("checker_interval_seconds", 1.0),
        }
    return {
        "output_dir": str(output),
        "prompts": config["prompts"],
        "runtime": dict(config["runtimes"][model]),
        "sampling": config["sampling"][model],
        "transport": transport,
    }


def rendered_call(config, output, filename, text, value, images=(), model="checker"):
    """Save the rendered prompt `text` as `filename` under the call's folder, then make the call."""
    prompt_dir = Path(output) / "rendered-prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    # Replaced whole: a unit written again (a task under the same id) is another call, not an error.
    partial = prompt_dir / (filename + ".partial")
    partial.write_text(yaml.safe_dump({"user": text}, allow_unicode=True))
    partial.replace(prompt_dir / filename)
    options = api_config(config, output, model)
    return call({**options, "prompts": str(prompt_dir)}, filename, value, images)


def task_row(pair, candidate, conditioned_on, number, recipe="sdg"):
    """The task row of one authored task, in the row format of NeMo Gym's GDP.pdf resources server."""
    document, criteria = pair["document"], candidate["criteria"]
    if not candidate.get("request") or not criteria:
        raise ValueError("Empty request/rubric")
    for criterion in criteria:
        if (
            not criterion.get("criterion")
            or not criterion.get("evidence_pages")
            or type(criterion.get("needs_visual")) is not bool
        ):
            raise ValueError("Invalid minimal criterion")
        references = criterion["evidence_pages"]
        if not isinstance(references, list | str | int) or isinstance(references, bool):
            raise ValueError("Invalid evidence references")
    return {
        "document_id": document["sha256"],
        "responses_create_params": {
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": candidate["request"]}]}
            ]
        },
        "verifier_metadata": {
            "task_id": f"{recipe}-{pair['pair_id'][:16]}-{conditioned_on}-{number:02d}",
            "domain": document["domain"],
            "prompt": candidate["request"],
            "criteria": [
                {"index": index, **criterion} for index, criterion in enumerate(criteria, 1)
            ],
            "document_manifest": document["document_manifest"],
            "source_pdf": document["pdf"],
        },
        "source": {
            "recipe": recipe,
            "conditioned_on": conditioned_on,
            "pair_id": pair["pair_id"],
            "source_verified": False,
            "tuple": pair["tuple"],
            "sampled_modes": pair["modes"],
            "source_pages": document["pages"],
            **({"card_id": pair["card_id"]} if pair.get("card_id") else {}),
            "authored_content_sha256": digest(candidate),
        },
    }


def reference_pages(values, page_count):
    """The 1-based PDF positions an author's page references name. Only numeric positions resolve."""
    result = set()
    for value in values if isinstance(values, list) else [values]:
        text = str(value).strip().replace("–", "-").replace("—", "-")
        explicit = re.search(r"\bPDF\s*(?:pages?|pp?\.?)?\s*([\d,\s-]+)", text, re.I)
        numeric = explicit.group(1).strip() if explicit else text
        if not re.fullmatch(r"\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*", numeric):
            continue
        for part in numeric.split(","):
            ends = [int(number.strip()) for number in part.split("-")]
            if len(ends) == 1:
                numbers = ends
            elif 0 <= ends[1] - ends[0] <= 2000:
                numbers = range(ends[0], ends[1] + 1)
            else:
                continue
            for number in numbers:
                if 1 <= number <= page_count:
                    result.add(number)
    return result
