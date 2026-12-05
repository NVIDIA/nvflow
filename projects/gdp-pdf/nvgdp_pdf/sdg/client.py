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

"""A small client for OpenAI-compatible chat endpoints: bounded transport retries, streamed replies, page
images as data URLs, and a response cache keyed by the full request.

A runtime is a mapping with `api_base`, `model`, and optionally `api_key_name` (the name of the environment
variable that holds the key), `timeout_seconds`, `max_attempts`, `stream`, `min_interval_seconds`,
`shared_rate_limit`, `retry_base_seconds`, `max_image_dimension` and `max_request_bytes`.
"""

import base64
import hashlib
import io
import json
import os
import threading
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
import yaml

from .storage import digest


def parse_json(text):
    # A hosted reasoning model can put its thinking inline before the answer.
    text = (text or "").split("</think>")[-1].strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        # Words around the answer: take the object or the list, whichever opens first.
        spans = [(text.find(a), text.rfind(b)) for a, b in ("{}", "[]")]
        for start, end in sorted(span for span in spans if 0 <= span[0] < span[1]):
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
        raise error


class ModelResponseError(ValueError):
    """A completed API call produced unusable output and may be retried."""


class ModelTransportError(RuntimeError):
    """A transient request failure exhausted the bounded transport attempts."""


class ModelRequestError(RuntimeError):
    """The provider rejected a request with a non-retryable HTTP status."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def read_chat_stream(response, calls, request_id):
    """Collect text deltas without accepting an interrupted response as complete."""
    body, message, finish = {}, {"role": "assistant"}, None
    started, reported = time.monotonic(), 0.0
    for line in response.iter_lines():
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if finish is None:
                break
            body["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
            return body
        chunk = json.loads(data)
        if chunk.get("error"):
            raise requests.ConnectionError("Model stream returned an error")
        for key in ("id", "model", "created", "usage"):
            if chunk.get(key) is not None:
                body[key] = chunk[key]
        for choice in chunk.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("SDG expects one response per request")
            delta = choice.get("delta") or {}
            for key in ("content", "reasoning_content", "reasoning", "refusal"):
                if delta.get(key) is not None:
                    message[key] = message.get(key, "") + delta[key]
            finish = choice.get("finish_reason") or finish
        if time.monotonic() - reported >= 60:
            calls.write(
                json.dumps(
                    {
                        "event": "stream_progress",
                        "request_id": request_id,
                        "elapsed_seconds": time.monotonic() - started,
                        "content_chars": len(message.get("content", "")),
                        "reasoning_chars": len(
                            message.get("reasoning_content", message.get("reasoning", ""))
                        ),
                    }
                )
                + "\n"
            )
            calls.flush()
            reported = time.monotonic()
    raise requests.ConnectionError("Model stream ended before its completion marker")


class ModelClient:
    _rate_lock = threading.Lock()
    _next_requests: dict[tuple[str, str], float] = {}

    def __init__(self, runtime, prompts, calls, cache):
        self.runtime = runtime
        self.prompts = Path(prompts)
        self.calls = calls
        self.cache = cache  # the grader's store of saved responses (load/save); unused by `post`
        self.session = requests.Session()
        key_name = runtime.get("api_key_name")
        if key_name:
            key = os.environ.get(key_name, "").strip()
            # Errors are saved and logged, so the value is never part of one.
            if not (key.isascii() and key.isprintable() and key):
                raise ValueError(f"{key_name} is unset or is not a usable API key")
            self.session.headers["Authorization"] = "Bearer " + key
        self.last_call = 0.0

    def post(self, payload, request_id):
        """Retry transport failures only; never resample a completed bad answer."""
        attempts = self.runtime.get("max_attempts", 1)
        if type(attempts) is not int or not 1 <= attempts <= 8:
            raise ValueError("max_attempts must be an integer from 1 to 8")
        endpoint = self.runtime["api_base"].rstrip("/") + "/chat/completions"
        rate_key = (endpoint, self.runtime["model"])
        for attempt in range(1, attempts + 1):
            interval = max(0, self.runtime.get("min_interval_seconds", 1))
            if self.runtime.get("shared_rate_limit", False):
                with self._rate_lock:
                    now = time.monotonic()
                    slot = max(now, self._next_requests.get(rate_key, now))
                    self._next_requests[rate_key] = slot + interval
            else:
                slot = max(time.monotonic(), self.last_call + interval)
                self.last_call = slot
            time.sleep(max(0, slot - time.monotonic()))
            started = time.monotonic()
            response, transport_error = None, None
            try:
                streaming = self.runtime.get("stream", False)
                transport_payload = (
                    {**payload, "stream": True, "stream_options": {"include_usage": True}}
                    if streaming
                    else payload
                )
                response = self.session.post(
                    endpoint,
                    json=transport_payload,
                    timeout=self.runtime.get("timeout_seconds", 900),
                    **({"stream": True} if streaming else {}),
                )
                if streaming and response.ok:
                    try:
                        body = read_chat_stream(response, self.calls, request_id)
                    finally:
                        response.close()
                    return body, time.monotonic() - started
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ) as error:
                transport_error = type(error).__name__
                response = None
            elapsed = time.monotonic() - started
            if response is not None and response.ok:
                return response.json(), elapsed
            status = response.status_code if response is not None else None
            self.calls.write(
                json.dumps(
                    {
                        "event": "transport_failure",
                        "request_id": request_id,
                        "model": self.runtime["model"],
                        "api_base": self.runtime["api_base"],
                        "attempt": attempt,
                        "status": status,
                        "error_type": transport_error,
                        "error_message": response.text[:2000] if response is not None else None,
                        "elapsed_seconds": elapsed,
                    }
                )
                + "\n"
            )
            self.calls.flush()
            retryable = transport_error is not None or status in (408, 429, 500, 502, 503, 504)
            if not retryable or attempt == attempts:
                message = (
                    f"{self.runtime['model']} failed after {attempt} HTTP attempt(s): "
                    f"{transport_error or ('HTTP ' + str(status))}"
                )
                if retryable:
                    raise ModelTransportError(message)
                raise ModelRequestError(message, status)
            delay = min(60, self.runtime.get("retry_base_seconds", 5) * 2 ** (attempt - 1))
            header = response.headers.get("Retry-After") if response is not None else None
            if header:
                try:
                    delay = max(delay, float(header))
                except ValueError:
                    try:
                        now = datetime.now(UTC)
                        delay = max(delay, (parsedate_to_datetime(header) - now).total_seconds())
                    except (ValueError, TypeError, OverflowError):
                        pass
            if delay > 300:
                raise RuntimeError("Retry-After exceeds 300 seconds; stop and resume later")
            # A 429 cools down every same-model client in this worker process.
            if self.runtime.get("shared_rate_limit", False):
                with self._rate_lock:
                    self._next_requests[rate_key] = max(
                        self._next_requests.get(rate_key, 0), time.monotonic() + delay
                    )
            time.sleep(delay)

    def image_url(self, path):
        path = Path(path)
        data = path.read_bytes()
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        max_edge = self.runtime.get("max_image_dimension")
        if max_edge:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as original:
                if max(original.size) > max_edge:
                    resized = original.convert("RGB")
                    resized.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                    buffer = io.BytesIO()
                    resized.save(buffer, format="PNG")
                    data, mime = buffer.getvalue(), "image/png"
        return f"data:{mime};base64," + base64.b64encode(data).decode()

    def complete(self, filename, replacements, sampling, metadata):
        """Fill the prompt file's `user` text, send it and return the reply's text. A reply that was saved
        for the same request is returned without a call."""
        source = (self.prompts / filename).read_bytes()
        prompt = yaml.safe_load(source)
        text = prompt["user"]
        for token, value in replacements.items():
            if token not in text:
                raise ValueError(f"{filename} is missing {token}")
            text = text.replace(token, value)
        messages = []
        if prompt.get("system", "").strip():
            messages.append({"role": "system", "content": prompt["system"].strip()})
        messages.append({"role": "user", "content": text})
        payload = {"model": self.runtime["model"], "messages": messages, **sampling}
        request_id = digest(
            {
                "payload": payload,
                "unit": metadata,
                "prompt_sha256": hashlib.sha256(source).hexdigest(),
                "model_revision": self.runtime.get("model_revision"),
                # A served model may come back on another host when a shard resumes. A runtime
                # without a model revision stays bound to its endpoint.
                **(
                    {}
                    if self.runtime.get("model_revision")
                    else {"api_base": self.runtime["api_base"].rstrip("/")}
                ),
            }
        )
        saved = self.cache.load(request_id)
        cached = saved is not None
        if cached:
            if saved["request_id"] != request_id or saved["response_sha256"] != digest(
                saved["body"]
            ):
                raise ValueError(f"Corrupt cached model response: {request_id}")
            body, elapsed = saved["body"], saved["elapsed_seconds"]
        else:
            body, elapsed = self.post(payload, request_id)
        choice = body["choices"][0]
        provenance = {
            "model": self.runtime["model"],
            "api_base": self.runtime["api_base"].rstrip("/"),
            "model_revision": self.runtime.get("model_revision"),
            "prompt_file": filename,
            "prompt_sha256": hashlib.sha256(source).hexdigest(),
            "sampling": sampling,
        }
        self.calls.write(
            json.dumps(
                {
                    **metadata,
                    **provenance,
                    "response": choice,
                    "usage": body.get("usage"),
                    "elapsed_seconds": elapsed,
                    "request_id": request_id,
                    "cached": cached,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self.calls.flush()
        message = choice["message"]
        answer = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        finish = choice.get("finish_reason")
        if not isinstance(answer, str) or not isinstance(reasoning, str):
            raise ModelResponseError("Model returned non-text content")
        if finish != "stop":
            raise ModelResponseError(f"Model response did not complete: {finish}")
        if not answer.strip():
            raise ModelResponseError("Model returned an empty response")
        if not cached:
            saved = {
                "request_id": request_id,
                "body": body,
                "response_sha256": digest(body),
                "elapsed_seconds": elapsed,
            }
            self.cache.save(request_id, saved)
        return {
            "content": answer,
            "reasoning": reasoning,
            "finish_reason": finish,
            "request_id": request_id,
            **provenance,
        }

    def close(self):
        self.session.close()


def make_client(runtime, prompts, calls, store):
    """A client whose `api_base` has its environment variables expanded. `store` holds its saved responses."""
    runtime = {**runtime, "api_base": os.path.expandvars(runtime["api_base"])}
    return ModelClient(runtime, prompts, calls, store)


def final_text(rollout):
    """The answer text of a completed rollout row, or None when the response did not complete."""
    response = rollout.get("response") or {}
    if response.get("status") != "completed" or response.get("error"):
        return None
    return "\n".join(
        part.get("text", "")
        for item in response.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )
