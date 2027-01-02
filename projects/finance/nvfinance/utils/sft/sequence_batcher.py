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
"""Bucket training data by total sequence length.

Counts each record's tokens with the tokenizer, over its messages as
nemo_rl.render_sft_data writes them.

Usage:
    python -m nvfinance.utils.sft.sequence_batcher \
        input.jsonl --output_dir /path/to/output --bucket_sizes 16000 32000 64000 \
        --tokenizer_path /path/to/tokenizer
"""

import argparse
import multiprocessing
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any

import orjson

from nvflow.utils import setup_logger

logger = setup_logger(__name__)

# Lines per process in one batch, which bounds the records held in memory.
BATCH_PER_WORKER = 64


def process_line(line: str, tokenizer: Any) -> tuple[dict, int] | None:
    """Return a JSONL line's record and the token count of its rendered turns."""
    line = line.strip()
    if not line:
        return None

    obj = orjson.loads(line)
    # Rendered turns carry every special token, so their text is the record's.
    texts = [message.get("content") or "" for message in obj["messages"]]
    obj["total_token_length"] = sum(
        len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts if text
    )

    return obj, obj["total_token_length"]


def available_cpus() -> int:
    """Return the number of CPUs this process may run on."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _count(line: str, tokenizer: Any) -> tuple[dict, int] | str | None:
    """Return ``process_line``'s result for ``line``, or its error's text."""
    try:
        return process_line(line, tokenizer)
    except Exception as error:
        return repr(error)


_worker_tokenizer: Any = None


def _adopt(tokenizer: Any) -> None:
    global _worker_tokenizer
    _worker_tokenizer = tokenizer


def _count_in_worker(line: str) -> tuple[dict, int] | str | None:
    return _count(line, _worker_tokenizer)


def bucket_for_length(length: int, sizes: list[int]) -> int | str:
    """Return bucket key for given length."""
    for size in sizes:
        if length <= size:
            return size
    return "overflow"


def process_file(
    input_path: Path,
    output_dir: Path,
    bucket_sizes: list[int],
    tokenizer: Any,
    workers: int = 1,
) -> dict[int | str, int]:
    """Process JSONL and write to bucket files, counting tokens in ``workers`` processes."""
    # Setup buckets
    keys: list[int | str] = bucket_sizes + ["overflow"]
    paths = {k: output_dir / f"{input_path.stem}_bucket_{k}.jsonl" for k in keys}
    counts: dict[int | str, int] = dict.fromkeys(keys, 0)

    processed = failed = 0
    start = time.time()

    with open(input_path, encoding="utf-8") as f_in, ExitStack() as stack:
        handles = {k: stack.enter_context(open(p, "w", encoding="utf-8")) for k, p in paths.items()}
        count: Callable[[list[str]], list[tuple[dict, int] | str | None]]
        if workers > 1:
            # A forked worker inherits the loaded tokenizer instead of unpickling it, and
            # a worker that dies fails the job instead of leaving it waiting.
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    workers,
                    mp_context=multiprocessing.get_context("fork"),
                    initializer=_adopt,
                    initargs=(tokenizer,),
                )
            )
            count = lambda lines: list(pool.map(_count_in_worker, lines, chunksize=8))  # noqa: E731
        else:
            count = lambda lines: [_count(line, tokenizer) for line in lines]  # noqa: E731

        while batch := list(islice(f_in, BATCH_PER_WORKER * workers)):
            for result in count(batch):
                if result is None:
                    continue
                if isinstance(result, str):
                    failed += 1
                    if failed <= 5:
                        logger.error(f"Error: {result}")
                    continue

                obj, length = result
                key = bucket_for_length(length, bucket_sizes)
                handles[key].write(orjson.dumps(obj).decode("utf-8") + "\n")
                counts[key] += 1
                processed += 1

                if processed % 50000 == 0:
                    rate = processed / (time.time() - start)
                    logger.info(f"Processed {processed:,} | {rate:.0f}/sec")

    logger.info(f"Done: {processed:,} processed, {failed:,} failed")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Bucket training data by sequence length")
    parser.add_argument("input_file", help="Input JSONL file")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--bucket_sizes", nargs="+", type=int, default=[16000, 32000, 64000])
    parser.add_argument(
        "--tokenizer_path", required=True, help="Tokenizer that counts each record's tokens"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=available_cpus(),
        help="processes that count tokens (default: the CPUs this job may use)",
    )
    # Keep for backward compat but ignore
    parser.add_argument("--to_bucket", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args()
    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    # Forked workers share the tokenizer; its own thread pool would not survive a fork.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logger.info(f"Loading tokenizer: {args.tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Buckets: {args.bucket_sizes}")
    logger.info(f"Workers: {args.workers}")

    counts = process_file(
        input_path, output_dir, args.bucket_sizes, tokenizer, workers=max(args.workers, 1)
    )

    # Log distribution
    logger.info("")
    logger.info("=" * 50)
    logger.info("BUCKET DISTRIBUTION")
    logger.info("=" * 50)
    total = sum(counts.values())
    for key in args.bucket_sizes + ["overflow"]:
        count = counts[key]
        pct = count / total * 100 if total else 0
        logger.info(f"  {str(key):<12}: {count:>8,} ({pct:>5.1f}%)")
    logger.info("=" * 50)
    logger.info(f"✅ Output: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
