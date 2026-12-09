#!/usr/bin/env bash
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
# Source in the Gym worker shell to add this project's verifier to Gym's component search.
_nvflow_finance_qa_plugin() {
    local stock=/opt/nemo-gym/resources_servers/equivalence_llm_judge
    # Some agent-only evaluation images omit this QA component entirely.
    [[ -d "$stock" ]] || return 0

    local sources root component first_root
    sources=$(cd "$(dirname "${BASH_SOURCE[0]}")/../nvfinance/utils/evaluation" && pwd) || return 1
    first_root=${NEMO_GYM_EXTRA_ROOTS:-}
    first_root=${first_root%%:*}
    if [[ -n "$first_root" && "$first_root/resources_servers/equivalence_llm_judge/finance_qa_verifier.py" -ef "$sources/finance_qa_verifier.py" ]]; then
        return 0
    fi
    root=$(mktemp -d "${TMPDIR:-/tmp}/nvflow-finance-qa.XXXXXXXX") || return 1
    component="$root/resources_servers/equivalence_llm_judge"
    mkdir -p "$component" || return 1
    # Keep Gym's existing app, config, and prebuilt venv available in the plugin.
    ln -s "$stock"/.venv "$stock"/* "$component/" || return 1
    ln -sfn "$sources"/finance_qa_{scoring,verifier}.py "$component/" || return 1
    export NEMO_GYM_EXTRA_ROOTS="$root${NEMO_GYM_EXTRA_ROOTS:+:$NEMO_GYM_EXTRA_ROOTS}"
}
_nvflow_finance_qa_plugin || return 1
unset -f _nvflow_finance_qa_plugin
