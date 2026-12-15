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
"""Health checks on the model servers NVFlow starts beside a job."""

MISSED_HEALTH_CHECKS = 5
# A check that gets no answer in this many seconds fails, so a server that accepts
# connections but hangs is counted too.
HEALTH_CHECK_SECONDS = 60
HEALTH_CHECK_INTERVAL_SECONDS = 120
# How often to look for a server that has not answered yet, before checks count.
HEALTH_CHECK_STARTUP_POLL_SECONDS = 15
# The servers run on the job's own nodes, so a proxy setting must not route the checks.
HEALTH_CHECK_CURL = f"curl -sf --noproxy '*' --max-time {HEALTH_CHECK_SECONDS}"
# At startup, a judge still silent this long after another one answered is left out,
# as the checks would count it down by then.
JUDGE_STARTUP_GRACE_SECONDS = MISSED_HEALTH_CHECKS * HEALTH_CHECK_INTERVAL_SECONDS
# Without the environment's model_endpoint_readiness_timeout_seconds, a job whose
# judges all stay silent this long ends, and its follow-up job tries again.
JUDGE_STARTUP_LIMIT_SECONDS = 3600
