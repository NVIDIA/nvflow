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
"""NVFlow imports without NeMo-Skills, which only its deprecated extra installs."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_run")

PROJECT_ROOT = Path(__file__).parents[1]
IMPORT_EVERY_MODULE = textwrap.dedent(
    """
    import importlib, importlib.abc, json, pkgutil, sys

    class NoNemoSkills(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == "nemo_skills":
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    sys.meta_path.insert(0, NoNemoSkills())
    import nvflow

    failures = {}
    for module in pkgutil.walk_packages(nvflow.__path__, "nvflow."):
        try:
            importlib.import_module(module.name)
        except ImportError as error:
            failures[module.name] = str(error)
    print(json.dumps(failures))
    """
)


def test_only_the_alias_saved_experiments_name_needs_nemo_skills() -> None:
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_EVERY_MODULE],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    failures = json.loads(result.stdout.splitlines()[-1])

    needing_nemo_skills = {name for name, error in failures.items() if "nemo_skills" in error}
    assert needing_nemo_skills == {"nvflow.integrations.nemo_skills.scripts"}
