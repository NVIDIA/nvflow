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
"""Shared storage and judge configuration for trace analysis workers."""

from __future__ import annotations

import hashlib
import json
import os
import signal
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePath
from urllib.parse import urlsplit


def check_separation(roots: list[PurePath]) -> None:
    if any(
        a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[:i]
    ):
        raise ValueError("collections and output_dir must be separate directories")


def digest(value: object) -> str:
    data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


@contextmanager
def claim_output(output: Path) -> Iterator[None]:
    """Use atomic directory creation on shared mounts without advisory file locks."""
    claim = output / ".analysis-in-progress"
    with ExitStack() as cleanup:
        # Defer termination between creating the claim and registering its cleanup.
        previous = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            if hasattr(signal, "pthread_sigmask")
            else None
        )
        try:
            claim.mkdir()
            cleanup.callback(claim.rmdir)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Analysis already claimed {output}. Check for an active writer."
            ) from exc
        finally:
            if previous is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        yield


def artifact_hashes(directory: Path, artifacts: tuple[str, ...]) -> dict[str, str]:
    """Hash without loading whole reports or requiring Python 3.11 on workers."""
    hashes = {}
    for name in artifacts:
        checksum = hashlib.sha256()
        with (directory / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(block)
        hashes[name] = checksum.hexdigest()
    return hashes


def judge_settings() -> tuple[str, str, str]:
    """Resolve explicitly enabled judge requests on the worker only."""
    url = os.environ.get("TRACE_JUDGE_URL", "").strip().rstrip("/")
    model = os.environ.get("TRACE_JUDGE_MODEL", "").strip()
    key = os.environ.get("TRACE_JUDGE_KEY", "").strip()
    if not url or not model or not key:
        raise ValueError(
            "The judge requires TRACE_JUDGE_URL, TRACE_JUDGE_MODEL and TRACE_JUDGE_KEY"
        )
    target = urlsplit(url)
    if (
        not target.hostname
        or target.username is not None
        or target.query
        or target.fragment
        or not (
            target.scheme == "https"
            or (target.scheme == "http" and target.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise ValueError("Use an HTTPS judge base URL or a loopback test server")
    return url, model, key
