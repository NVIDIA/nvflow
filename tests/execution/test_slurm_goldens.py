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
"""Golden direct-Slurm submissions of maintained workflows.

Each case plans a maintained workflow for a synthetic remote Slurm target and submits it
through the direct Slurm engine. Everything runs for real down to NeMo-Run except the SSH
connection: a recording tunnel captures every remote command, rsync and submitted sbatch
script, and answers Slurm with fake job IDs. The normalized result must match
``goldens/slurm/<case>/``; set ``NVFLOW_UPDATE_GOLDENS=1`` to rewrite it, then review the diff.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib
import io
import json
import os
import re
import shutil
import tarfile
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_run")

import nemo_run  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDENS = Path(__file__).resolve().parent / "goldens" / "slurm"
UPDATE = os.environ.get("NVFLOW_UPDATE_GOLDENS") == "1"
REMOTE_JOB_DIR = "/remote/jobs"
# Fake Slurm job IDs from 800001, renumbered in the goldens from 700001; the two ranges keep
# normalization from renumbering an ID twice.
FIRST_JOB_ID = 800001
FIRST_GOLDEN_JOB_ID = 700001
JOB_ID = re.compile(r"\b8\d{5}\b")

# The keys NVFlow forwards from the launching shell when they are set.
FORWARDED_KEYS = (
    "AZURE_OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "NGC_API_KEY",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "WANDB_API_KEY",
)
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
TOKEN_LIKE = re.compile(
    r"nvapi-|\bhf_[A-Za-z0-9]{10}|\bsk-[A-Za-z0-9]{10}|\bghp_|\bAKIA[0-9A-Z]{12}"
)
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# NeMo-Run writes each job's command to a script the sbatch script runs from its /nemo_run mount.
CONTAINER_MOUNTS = re.compile(r"--container-mounts (\S+)")
COMMAND_SCRIPT = re.compile(r"bash /nemo_run/scripts/([\w.-]+\.sh)")

TARGET = f"""\
executor: slurm
ssh_tunnel:
  host: login.example
  user: golden
  job_dir: {REMOTE_JOB_DIR}
  identity: /home/golden/.ssh/id_golden
account: acct
partition: batch
cpu_partition: cpu
gpus_per_node: 8
job_name_prefix: golden_
extra_sbatch_args: ["--qos=normal"]
timeouts:
  batch: "04:00:00"
  cpu: "04:00:00"
containers:
  nemo-skills: ns-image
  vllm: vllm-image
  sglang: sglang-image
  nemo-rl: rl-image
  nemo-gym: gym-image
env_vars: [HF_HOME=/hf]
mounts: ['/workspace:/workspace', '/hf:/hf']
"""

# Case -> (workflow, judge_servers override for its Gym rollouts or None).
CASES: dict[str, tuple[str, int | None]] = {
    "finance-eval-smoke-shared-judge": ("projects/finance/workflows/eval/smoke.yaml", 1),
    "finance-grpo-qwen3_4b": ("projects/finance/workflows/grpo/qwen3_4b.yaml", None),
    "finance-sdg-document-grounded": (
        "projects/finance/workflows/sdg/document-grounded-sdg.yaml",
        None,
    ),
    "finance-sft-qwen3_4b": ("projects/finance/workflows/sft/qwen3_4b.yaml", None),
    "hopchain-image-filter-demo": ("projects/hopchain/workflows/image_filter/demo.yaml", None),
}
# Engine entry points whose use each case records, so the goldens keep covering all of them.
SUBMIT_PATHS = (
    "_disable_requeue",
    "_submit_command",
    "_submit_generation",
    "_submit_host_cleanup",
    "_submit_nemo_rl",
    "_submit_pipeline",
)


class _MissingFilesystem:
    def batch_exists(self, paths):
        return dict.fromkeys(paths, False)

    def batch_completion_matches(self, probes):
        return [False] * len(probes)

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: False


class _Recorder:
    """Every scheduler-facing action of one submission, with fake Slurm replies."""

    def __init__(self, mirror: Path) -> None:
        self.mirror = mirror
        self.calls: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.connections = 0
        self.real_connections = 0
        self._next_job = FIRST_JOB_ID

    def local(self, path: str) -> Path:
        text = str(path)
        if text == REMOTE_JOB_DIR or text.startswith(REMOTE_JOB_DIR + "/"):
            return self.mirror / text[len(REMOTE_JOB_DIR) :].lstrip("/")
        return Path(text)

    def _job(self) -> int:
        job, self._next_job = self._next_job, self._next_job + 1
        return job

    def run(self, command: str) -> Any:
        from invoke.runners import Result

        stdout = ""
        if command.startswith("sbatch <<"):
            job = self._job()
            script = command.split("\n", 1)[1].rsplit("NVFLOW_SBATCH_EOF", 1)[0]
            self.calls.append({"kind": "sbatch-heredoc", "job": job, "script": script})
            stdout = f"Submitted batch job {job}\n"
        elif command.startswith("sbatch "):
            job = self._job()
            *arguments, script_path = command.split()
            script = self.local(script_path).read_text(encoding="utf-8")
            self.calls.append(
                {
                    "kind": "sbatch",
                    "job": job,
                    "arguments": " ".join(arguments),
                    "directory": str(Path(script_path).parent),
                    "script": script,
                    "commands": self._command_scripts(script),
                }
            )
            stdout = f"{job}\n"
        else:
            if command.startswith("sacct"):
                match = re.search(r"-j (\S+)", command)
                stdout = (
                    "JobID|JobName|Partition|Account|AllocCPUS|State|ExitCode\n"
                    f"{match.group(1) if match else ''}|job|batch|acct|1|PENDING|0:0\n"
                )
            else:
                # A fresh cluster: mounts exist, folders are writable, and no output exists yet.
                missing = re.findall(r'if \[ ! -f "[^"]+" \]; then echo "([^"]+)"; fi', command)
                present = [f"{index}:Y" for index in re.findall(r'echo "(\d+):Y"', command)]
                stdout = "\n".join(missing + present)
            self.calls.append({"kind": "run", "command": command})
        return Result(stdout=stdout, stderr="", exited=0, command=command)

    def _command_scripts(self, script: str) -> dict[str, str]:
        """The command scripts an sbatch script runs, read through each step's /nemo_run mount.

        A step names its mount on its srun line; Ray-on-Slurm scripts set the command apart,
        so their one /nemo_run mount is taken from the whole script.
        """
        commands: dict[str, str] = {}
        script_sources = {
            source
            for source in re.findall(r"([^\s,\"':=]+):/nemo_run(?=[\s,\"':]|$)", script)
            if source.startswith(REMOTE_JOB_DIR + "/")
        }
        for line in script.splitlines():
            names = COMMAND_SCRIPT.findall(line)
            if not names:
                continue
            mounts = CONTAINER_MOUNTS.search(line)
            sources = [
                mount.split(":")[0]
                for mount in (mounts.group(1).split(",") if mounts else ())
                if mount.split(":")[1:2] == ["/nemo_run"]
            ] or sorted(script_sources)
            assert len(sources) == 1, f"step without one /nemo_run mount: {line[:120]}"
            for name in names:
                commands[name] = self.local(f"{sources[0]}/scripts/{name}").read_text(
                    encoding="utf-8"
                )
        return commands

    def transfer(self, kind: str, source: str, target: str) -> None:
        self.calls.append({"kind": kind, "source": str(source), "target": str(target)})


class _FakeSession:
    """Stands in for the Fabric connection of an SSH tunnel."""

    def __init__(self, recorder: _Recorder) -> None:
        self.recorder = recorder
        self.is_connected = True

    def run(self, command: str, hide: bool = True, warn: bool = False, **_kwargs: Any) -> Any:
        return self.recorder.run(command)

    def put(self, local_path: str, remote_path: str) -> None:
        self.recorder.transfer("put", local_path, remote_path)
        destination = self.recorder.local(remote_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if Path(local_path).is_dir():
            shutil.copytree(local_path, destination, dirs_exist_ok=True)
        else:
            shutil.copy(local_path, destination)

    def get(self, remote_path: str, local_path: str) -> None:
        self.recorder.transfer("get", remote_path, local_path)

    def close(self) -> None:
        self.is_connected = False


@dataclasses.dataclass(kw_only=True)
class RecordingTunnel(nemo_run.SSHTunnel):
    """An SSH tunnel whose connection records instead of connecting.

    Module level, because NeMo-Run saves tunnels with experiments and rebuilds them by
    import path. Cleanup closes the connection as a real tunnel's does, so the next use
    opens and counts another.
    """

    recorder: ClassVar[_Recorder | None] = None

    def connect(self) -> None:
        session = getattr(self, "session", None)
        if session is None or not session.is_connected:
            assert self.recorder is not None, "RecordingTunnel used outside a golden submission"
            self.session = _FakeSession(self.recorder)
            self.recorder.connections += 1


def _fake_package(self: Any, path: Any, job_dir: str, name: str) -> str:
    """A tiny fixed archive: the sbatch scripts depend on where code lands, not on its bytes."""
    del self, path
    archive = Path(job_dir) / f"{name}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    data = b"golden\n"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("GOLDEN")
        info.size, info.mtime = len(data), 0
        tar.addfile(info, io.BytesIO(data))
    return str(archive)


def _scrub_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Remove every secret-looking variable; return the removed values for the leak check."""
    removed = [
        value for name, value in os.environ.items() if SECRET_NAME.search(name) and len(value) >= 8
    ]
    for name in list(os.environ):
        if SECRET_NAME.search(name):
            monkeypatch.delenv(name)
    for name in FORWARDED_KEYS:
        monkeypatch.setenv(name, f"golden-{name.lower()}")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "hf" / "token"))
    monkeypatch.setenv("NVFLOW_CONFIG_DIR", str(tmp_path))
    return removed


def _forget_earlier_submissions() -> None:
    """Drop the tunnels, reusable code and job handles a process keeps between submissions."""
    from nvflow.cluster import access
    from nvflow.integrations.nemo_run import experiments

    access.clear_tunnel_cache()
    registries: list[dict[str, Any]] = [experiments.CODE_REUSE]
    lookups: list[Any] = [experiments.experiment_handles]
    try:
        import nemo_skills.pipeline.utils.exp as skills_exp
    except ImportError:
        pass
    else:
        registries.append(skills_exp.REUSE_CODE_EXP)
        lookups.append(skills_exp.get_exp_handles)
    # Cleared in place: NeMo-Skills' generation holds its own reference to the registry.
    for registry in registries:
        registry.clear()
    for handles in lookups:
        handles.cache_clear()


def _submit(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[_Recorder, Any]:
    """Plan and submit *case* through the direct Slurm engine with a recording tunnel."""
    import nemo_run.config as run_config

    import nvflow.execution.engines.slurm as slurm_engine
    import nvflow.integrations.nemo_gym.native_rollout as native_rollout
    import nvflow.project.packaging as packaging
    from nvflow import load_workflow
    from nvflow.cluster import bind_target_config
    from nvflow.execution import TargetBinding, WorkflowPlanner
    from nvflow.execution.engines.base import EngineContext
    from nvflow.execution.target import resolve_target

    workflow, judge_servers = CASES[case]
    recorder = _Recorder(tmp_path / "remote")
    monkeypatch.setattr(RecordingTunnel, "recorder", recorder)

    def rsync(_session: Any, source: str, target: str, **_kwargs: Any) -> None:
        recorder.transfer("rsync", source, target)
        shutil.copytree(source, recorder.local(target) / Path(source).name, dirs_exist_ok=True)

    # Invoke mirrors stdin for the local commands packaging runs; a launcher has none to give.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr(run_config, "_NEMORUN_HOME", str(tmp_path / "nemo_run_home"))
    # Every SSH tunnel, whoever builds it, records instead of connecting; a real
    # connection attempt is counted and fails the case.
    tunnel_client = importlib.import_module("nemo_run.core.tunnel.client")

    def real_connection(*_args: Any, **_kwargs: Any) -> Any:
        recorder.real_connections += 1
        raise ConnectionRefusedError("golden submissions never open a real SSH connection")

    monkeypatch.setattr(nemo_run, "SSHTunnel", RecordingTunnel)
    monkeypatch.setattr(tunnel_client, "SSHTunnel", RecordingTunnel)
    monkeypatch.setattr(tunnel_client, "Connection", real_connection)
    _forget_earlier_submissions()
    monkeypatch.setattr(importlib.import_module("nemo_run.run.experiment"), "rsync", rsync)
    monkeypatch.setattr(packaging.ProjectOverlayPackager, "package", _fake_package)
    monkeypatch.setattr(packaging.ProjectOverlayPackager, "setup", lambda _self: None)
    for name in SUBMIT_PATHS:
        original = getattr(slurm_engine, name)

        def recorded(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any):
            recorder.paths.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(slurm_engine, name, recorded)
    if judge_servers is not None:
        parse = native_rollout.parse_rollout_config
        monkeypatch.setattr(
            native_rollout,
            "parse_rollout_config",
            lambda config, **kwargs: replace(parse(config, **kwargs), judge_servers=judge_servers),
        )

    target_path = tmp_path / "golden-slurm.yaml"
    target_path.write_text(TARGET, encoding="utf-8")
    definition = load_workflow(PROJECT_ROOT / workflow)
    binding = TargetBinding.resolve(definition.cluster, "golden-slurm")
    resolved = resolve_target(binding, target_path)
    with bind_target_config(resolved.source_path):
        graph = WorkflowPlanner(
            definition, binding, filesystem=_MissingFilesystem()
        ).execution_graph(resolved, None, None, live=False)
    if graph.provenance is not None:
        graph = replace(graph, provenance=replace(graph.provenance, submittable=True, clean=True))
    project, _, relative = workflow.removeprefix("projects/").partition("/workflows/")
    try:
        receipt = slurm_engine.DirectSlurmEngine().submit(
            graph,
            EngineContext(
                target=resolved,
                project_context=definition.project_context,
                platform_source="golden",
                cache_dir=tmp_path / "cache",
                workflow=f"{project}:{relative.removesuffix('.yaml')}",
            ),
        )
    finally:
        _forget_earlier_submissions()
    return recorder, receipt


def _job_name(script: str) -> str:
    match = re.search(r"^#SBATCH --job-name=(\S+)", script, re.MULTILINE)
    return re.sub(r"[^A-Za-z0-9._-]", "_", match.group(1)) if match else "job"


def _canonical_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order the jobs of one experiment by name: NeMo-Run launches independent jobs in any order."""
    ordered: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []

    def flush() -> None:
        ordered.extend(sorted(run, key=lambda call: (_job_name(call["script"]), call["script"])))
        run.clear()

    for call in calls:
        if call["kind"] == "sbatch" and (not run or run[-1]["directory"] == call["directory"]):
            run.append(call)
            continue
        flush()
        if call["kind"] == "sbatch":
            run.append(call)
        else:
            ordered.append(call)
    flush()
    return ordered


def _sorted_exports(text: str) -> str:
    """Sort each run of ``export`` lines: NeMo-Skills, which still submits deprecated
    generation, forwards keys from a set."""
    lines, result, index = text.split("\n"), [], 0
    while index < len(lines):
        if not lines[index].startswith("export "):
            result.append(lines[index])
            index += 1
            continue
        exports, last, cursor = [], index, index
        while cursor < len(lines) and (lines[cursor].startswith("export ") or not lines[cursor]):
            if lines[cursor]:
                exports.append(lines[cursor])
                last = cursor
            cursor += 1
        spaced = any(not lines[position] for position in range(index, last))
        for position, line in enumerate(sorted(exports)):
            result.append(line)
            if spaced and position < len(exports) - 1:
                result.append("")
        index = last + 1
    return "\n".join(result)


def _normalize(
    text: str, roots: dict[str, str], job_ids: dict[int, int], server_ports: set[str]
) -> str:
    for root, label in sorted(roots.items(), key=lambda item: -len(item[0])):
        text = text.replace(root, label)
    # NeMo-Skills generation picks a random port per server; its client gets the same one.
    for port in server_ports:
        text = re.sub(rf"\b{port}\b", "<SERVER_PORT>", text)
    text = re.sub(r"(?<=_)1[6-9]\d{8}(?:\d{9})?\b", "<TS>", text)
    text = UUID.sub("<UUID>", text)
    text = re.sub(r"NEMO_SKILLS_SANDBOX_PORT=\d+", "NEMO_SKILLS_SANDBOX_PORT=<PORT>", text)
    text = re.sub(r"sha256:[0-9a-f]{64}", "sha256:<DIGEST>", text)
    text = JOB_ID.sub(lambda match: str(job_ids.get(int(match.group(0)), match.group(0))), text)
    text = re.sub(
        r"(--dependency=\w+):([\d:]+)",
        lambda match: match.group(1) + ":" + ":".join(sorted(match.group(2).split(":"), key=int)),
        text,
    )
    text = re.sub(
        r"--container-env=(\S+)",
        lambda match: "--container-env=" + ",".join(sorted(match.group(1).split(","))),
        text,
    )
    return _sorted_exports(text)


def _tidy(text: str) -> str:
    """Without trailing spaces and with a final newline, as the repository's hooks keep text."""
    return "\n".join(line.rstrip() for line in text.splitlines()) + "\n"


def _sorted_status_queries(lines: list[str]) -> list[str]:
    """Move job-status queries to a closing tally: NeMo-Run sends them at timing-dependent points."""
    queries = [line for line in lines if line.startswith("run sacct ")]
    tally = [f"{query}  x{queries.count(query)}" for query in sorted(set(queries))]
    others = [line for line in lines if not line.startswith("run sacct ")]
    return [*others, "# job-status queries, in any order:", *tally]


def _sorted_lists(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_lists(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        items = [_sorted_lists(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    return value


def _render(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The normalized golden files of *case*: calls, submitted scripts and the receipt."""
    removed_secrets = _scrub_environment(tmp_path, monkeypatch)
    recorder, receipt = _submit(case, tmp_path, monkeypatch)
    assert not recorder.real_connections, "the submission tried to open a real SSH connection"
    calls = _canonical_calls(recorder.calls)
    job_ids: dict[int, int] = {}
    for call in calls:
        if call["kind"] in {"sbatch", "sbatch-heredoc"}:
            job_ids[call["job"]] = FIRST_GOLDEN_JOB_ID + len(job_ids)
    roots = {}
    for root, label in ((tmp_path / "nemo_run_home", "<NEMORUN_HOME>"), (tmp_path, "<TMP>")):
        roots[str(root)] = label
        roots[str(root.resolve())] = label

    server_ports = {
        port
        for call in calls
        for text in (call.get("script", ""), *call.get("commands", {}).values())
        for port in re.findall(r"\bserver\.port=(\d+)", text)
    }

    def clean(text: str) -> str:
        return _normalize(text, roots, job_ids, server_ports)

    def clean_file(text: str) -> str:
        return _tidy(clean(text))

    paths = ", ".join(
        f"{name} x{recorder.paths.count(name)}" for name in sorted(set(recorder.paths))
    )
    files: dict[str, str] = {}
    lines = [f"# engine paths: {paths}", f"# ssh connections: {recorder.connections}"]
    jobs = 0
    for call in calls:
        kind = call["kind"]
        if kind in {"sbatch", "sbatch-heredoc"}:
            suffix = "heredoc" if kind == "sbatch-heredoc" else _job_name(call["script"])
            folder = f"jobs/{jobs:03d}-{suffix}"
            jobs += 1
            files[f"{folder}/sbatch.sh"] = clean_file(call["script"])
            for script_name, text in call.get("commands", {}).items():
                files[f"{folder}/scripts/{script_name}"] = clean_file(text)
            if kind == "sbatch":
                lines.append(f"{clean(call['arguments'])} {clean(call['directory'])}/  # {folder}")
            else:
                lines.append(f"sbatch <<NVFLOW_SBATCH_EOF  # {folder}")
        elif kind == "run":
            lines.append("run " + clean(call["command"]).replace("\n", "\\n"))
        else:
            lines.append(f"{kind} {clean(call['source'])} -> {clean(call['target'])}")
    # Each line is normalized already; normalizing again would renumber its job IDs twice.
    files["calls.txt"] = _tidy("\n".join(_sorted_status_queries(lines)))
    # Renumber job IDs before sorting, so the order does not follow NeMo-Run's launch order.
    receipt_data = json.loads(clean(json.dumps(dataclasses.asdict(receipt), default=str)))
    # The project's commit changes with every commit to the repository.
    if (receipt_data.get("provenance") or {}).get("commit"):
        receipt_data["provenance"]["commit"] = "<COMMIT>"
    files["receipt.json"] = json.dumps(_sorted_lists(receipt_data), indent=2, sort_keys=True) + "\n"

    rendered = "\n".join(files.values())
    leaked = sum(1 for value in removed_secrets if value in rendered)
    assert not leaked, f"{leaked} secret value(s) from the environment reached the goldens"
    assert not TOKEN_LIKE.search(rendered), "a token-like string reached the goldens"
    return files


def _golden_files(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    "case",
    [
        # SFT prepares its data, and HopChain filters images, through NeMo-Skills.
        pytest.param(case, marks=pytest.mark.requires_nemo_skills)
        if case in {"finance-sft-qwen3_4b", "hopchain-image-filter-demo"}
        else case
        for case in sorted(CASES)
    ],
)
def test_slurm_submission_matches_golden(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _render(case, tmp_path, monkeypatch)
    directory = GOLDENS / case
    if UPDATE:
        shutil.rmtree(directory, ignore_errors=True)
        for name, text in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return
    expected = _golden_files(directory)
    assert sorted(files) == sorted(expected), (
        f"{case}: submitted jobs differ from the goldens; review, then rerun with "
        "NVFLOW_UPDATE_GOLDENS=1"
    )
    for name in sorted(files):
        if files[name] != expected[name]:
            diff = "".join(
                difflib.unified_diff(
                    expected[name].splitlines(keepends=True),
                    files[name].splitlines(keepends=True),
                    f"golden/{case}/{name}",
                    f"rendered/{case}/{name}",
                )
            )
            pytest.fail(f"{case}/{name} differs from its golden:\n{diff[:6000]}")


def test_goldens_cover_every_submission_path() -> None:
    covered: set[str] = set()
    for case in CASES:
        header = (GOLDENS / case / "calls.txt").read_text(encoding="utf-8").splitlines()[0]
        covered.update(re.findall(r"(_\w+) x\d+", header))
    assert covered == set(SUBMIT_PATHS)
