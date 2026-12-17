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

"""Hosted-model cost of a run.

Every worker logs its hosted calls to api-cost.jsonl in its stage folder: one row per call, with the cost a
LiteLLM proxy reports in its response header (x-litellm-response-cost, USD). An endpoint without that header is
counted as calls without a cost. A cached response makes no call and costs nothing. `install` adds the logging
to the model client of the running worker; `summarize` adds up a run folder, and the filter stage saves the
result as cost.json. GPU time is not counted here: it is in the scheduler's accounting of the run's jobs.
"""

import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

from .storage import rows as read_rows

HEADER = "x-litellm-response-cost"
_LOCK = threading.Lock()


def install(log_path, stage):
    """Log every hosted model call this process makes, with its cost header, to log_path.

    Wraps ModelClient.__init__ so each client's HTTP session reports its responses. Calls to a local model
    server (no API key in the runtime, no cost header) are not logged. Never raises into the caller.
    """
    from .client import ModelClient

    if getattr(ModelClient, "_cost_log", None):
        ModelClient._cost_log = (str(log_path), stage)
        return
    ModelClient._cost_log = (str(log_path), stage)
    original = ModelClient.__init__

    def init(self, runtime, *args, **kwargs):
        original(self, runtime, *args, **kwargs)
        hosted = bool(runtime.get("api_key_name"))

        def record(response, *_, **__):
            try:
                value = response.headers.get(HEADER)
                if value is None and not hosted:
                    return
                try:
                    cost = float(value)
                except (TypeError, ValueError):
                    cost = None
                path, name = ModelClient._cost_log
                row = {
                    "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "stage": name,
                    "model": runtime.get("model"),
                    "status": response.status_code,
                    "cost": cost,
                    "job": os.environ.get("SLURM_JOB_ID"),
                }
                with _LOCK, open(path, "a") as stream:
                    stream.write(json.dumps(row) + "\n")
            except Exception:  # cost logging must never fail a model call
                pass

        self.session.hooks["response"].append(record)

    ModelClient.__init__ = init


def api_cost(rows):
    """Total and per-model cost of logged calls. A call without a readable cost header is counted, not priced."""
    models = defaultdict(lambda: {"calls": 0, "cost_usd": 0.0, "calls_without_cost": 0})
    for row in rows:
        entry = models[row.get("model") or "unknown"]
        entry["calls"] += 1
        if isinstance(row.get("cost"), int | float):
            entry["cost_usd"] += row["cost"]
        else:
            entry["calls_without_cost"] += 1
    for entry in models.values():
        entry["cost_usd"] = round(entry["cost_usd"], 6)
    return {
        "calls": sum(m["calls"] for m in models.values()),
        "cost_usd": round(sum(m["cost_usd"] for m in models.values()), 6),
        "calls_without_cost": sum(m["calls_without_cost"] for m in models.values()),
        "by_model": dict(models),
    }


def summarize(run_dir, kept=None):
    """Hosted calls and their cost per stage of a run folder, the total, and the cost per kept task."""
    stages = {}
    run_dir = Path(run_dir)
    logs = [*run_dir.glob("*/api-cost.jsonl"), *run_dir.glob("*/shard-*/api-cost.jsonl")]
    for log in sorted(logs):
        stages.setdefault(log.relative_to(run_dir).parts[0], []).extend(read_rows(log))
    total = api_cost([row for rows in stages.values() for row in rows])
    return {
        "stages": {name: api_cost(rows) for name, rows in stages.items()},
        "total": total,
        "kept_tasks": kept,
        "cost_usd_per_kept_task": round(total["cost_usd"] / kept, 6) if kept else None,
    }
