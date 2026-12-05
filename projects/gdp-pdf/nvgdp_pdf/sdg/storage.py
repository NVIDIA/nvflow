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

"""Atomic JSON files, JSONL rows and checksums for resumable runs."""

import glob
import hashlib
import json
import os
import tempfile
from pathlib import Path


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def rows(path):
    # OCR may contain Unicode NEL/paragraph separators inside JSON strings.
    # JSONL records are separated by LF, not every Unicode line boundary.
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def gather(pattern):
    """Rows of every file a path or pattern names (one file per shard); none when nothing matches."""
    return (
        [row for path in sorted(glob.glob(str(pattern))) for row in rows(path)] if pattern else []
    )


def in_shard(key, shard):
    """Whether the row named `key` is in shard [index, count]. The split follows the key, not the row's
    place in its file, so a row added or removed moves no other row to another shard."""
    index, count = shard
    return int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % count == index


def no_answer(error):
    """Whether an error is a model call that got no answer (refused, dropped, no key; calls.call marks it).
    Such a call is sent again on a rerun. An unusable answer or a bad task is final: a rerun cannot change it."""
    return bool(getattr(error, "no_answer", False))


def systemic(errors, total):
    """Whether a stage's units without an answer mean the stage failed, to be run again: more than 3 and more
    than 10% of the units tried, or all of them. Final errors are listed in the summary and do not count."""
    return errors > max(3, total * 0.1) or 0 < total == errors


def finish(output, summary, failed=None):
    """Record how a stage ended. A stage that finished leaves completion.json, which is what marks it as
    done for a later run; one that did not leaves its summary in failure.json and raises `failed`."""
    output = Path(output)
    if failed:
        (output / "completion.json").unlink(missing_ok=True)
        atomic_json(output / "failure.json", summary)
        raise RuntimeError(failed)
    (output / "failure.json").unlink(missing_ok=True)
    atomic_json(output / "completion.json", summary)
    return summary


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values))
    temporary.replace(path)
