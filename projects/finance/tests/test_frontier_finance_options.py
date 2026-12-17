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

"""FrontierFinance runs with context management, and offers a run without it as an option."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[1]
WORKFLOWS = PROJECT / "workflows/eval"
OFF = "frontier_finance_no_context_management"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _agent(benchmark: dict) -> dict:
    return benchmark["gym"]["frontier_finance_benchmark_agent"]["responses_api_agents"][
        "finance_agent"
    ]


def _switches(benchmark: dict) -> tuple[bool, bool]:
    agent = _agent(benchmark)
    return agent["truncate_on_overflow"], agent["truncate_on_window_cut"]


def test_frontier_finance_manages_its_context_and_the_option_does_not() -> None:
    catalog = _load("base.yaml")["benchmarks"]

    assert _switches(catalog["frontier_finance"]) == (True, True)
    assert _switches(catalog[OFF]) == (False, False)


def test_the_option_is_otherwise_the_same_benchmark() -> None:
    catalog = _load("base.yaml")["benchmarks"]
    on, off = catalog["frontier_finance"], catalog[OFF]

    assert {k: v for k, v in off.items() if k != "gym"} == {
        k: v for k, v in on.items() if k != "gym"
    }
    assert {k: v for k, v in off["gym"].items() if k != "frontier_finance_benchmark_agent"} == {
        k: v for k, v in on["gym"].items() if k != "frontier_finance_benchmark_agent"
    }
    differing = {k for k in _agent(on) | _agent(off) if _agent(on).get(k) != _agent(off).get(k)}
    assert differing == {"truncate_on_overflow", "truncate_on_window_cut"}


def _benchmark_models(node: object) -> list[dict]:
    """Every preset's benchmark_models, wherever the presets file nests them."""
    if isinstance(node, dict):
        found = [node["benchmark_models"]] if isinstance(node.get("benchmark_models"), dict) else []
        return found + [m for value in node.values() for m in _benchmark_models(value)]
    if isinstance(node, list):
        return [m for value in node for m in _benchmark_models(value)]
    return []


def test_every_model_runs_the_option_with_its_frontier_finance_settings() -> None:
    mapped = [m for m in _benchmark_models(_load("eval_presets.yaml")) if "frontier_finance" in m]

    assert mapped
    for benchmark_models in mapped:
        assert benchmark_models[OFF] == benchmark_models["frontier_finance"]


def test_the_baselines_do_not_run_the_option_by_default() -> None:
    environments = _load("baselines.yaml")["environments"]

    assert "frontier_finance" in environments
    assert OFF not in environments


@pytest.mark.requires_nemo
def test_a_checkpoint_eval_that_lists_both_gives_gym_each_ones_switches(tmp_path: Path) -> None:
    from nvflow.core.workflow_definition import load_workflow
    from nvflow.execution import TargetBinding, WorkflowPlanner
    from nvflow.execution.target import resolve_target

    workflow = load_workflow(
        PROJECT / "tests/data/frontier_finance_options.yaml", project_dir=PROJECT
    )
    site = tmp_path / "site.yaml"
    site.write_text("executor: slurm\n")
    binding = TargetBinding.resolve(workflow.cluster, "site")
    graph = WorkflowPlanner(workflow, binding).execution_graph(
        resolve_target(binding, site), stages=["eval"], live=False
    )
    tasks = [task for stage in graph.stages for task in stage.tasks]

    def switches(benchmark: str) -> list[str]:
        [task] = [
            t
            for t in tasks
            if f"-step231-{benchmark}-job-0-collect-rollouts-chunk-0-attempt-0" in t.name
        ]
        commands = "\n".join(str(command.command) for command in task.commands)
        return sorted(set(re.findall(r"truncate_on_(?:overflow|window_cut)=\w+", commands)))

    assert switches("frontier_finance") == [
        "truncate_on_overflow=true",
        "truncate_on_window_cut=true",
    ]
    assert switches(OFF) == ["truncate_on_overflow=false", "truncate_on_window_cut=false"]
