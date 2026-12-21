# Tests

This directory contains platform contract and cross-project integration tests.
Project-owned behavior is tested beside each maintained project under
`projects/<name>/tests/`.

## Running Tests

```bash
# Complete platform and recipe suite
uv run pytest

# Lightweight tests that do not require the NeMo dependency stack
uv run pytest -m "not requires_nemo and not requires_nemo_skills"

# Parallel execution
uv run pytest -n auto

# One test module
uv run pytest tests/test_core.py

# Run with coverage
uv run pytest --cov=nvflow --cov-report=html
```

## Test Structure

```text
tests/
├── fixtures/                    # Stable command/config snapshots
├── cluster/                     # Cluster configuration, tunnel, paths and time limits
├── execution/goldens/slurm/     # Golden direct-Slurm submissions of maintained workflows
├── test_architecture_*.py       # Package and dependency boundaries
├── test_project_*.py            # Project/recipe contracts and packaging
├── test_workflow_*.py           # Workflow loading and validation
└── test_*.py                    # Platform integration and utility tests

projects/<name>/tests/           # Domain behavior owned by that project
```

Project-environment tests use temporary caches and verify each project resolves
without installing sibling projects. Normal unit tests disable transparent CLI
handoff so in-process fakes remain deterministic.

## Writing Tests

### Unit Tests

Test individual components in isolation:

```python
def test_my_function():
    result = my_function(input_data)
    assert result == expected_output
```

### Full-dependency tests

Tests requiring the installed NeMo-Run stack, or comparing against NeMo-Skills,
use `requires_nemo`. Tests that plan or run work still needing NeMo-Skills, such as
its deprecated generation API, which needs the `nemo-skills` extra, also use
`requires_nemo_skills`:

```python
@pytest.mark.requires_nemo
def test_workflow_plan():
    ...
```

`NVFLOW_TEST_UNINSTALLED=nemo_skills` makes importing NeMo-Skills fail, as in the
default `execution` install; its package metadata stays visible. The `nemo` CI
lane runs
`-m "requires_nemo and not requires_nemo_skills"` that way too.

Pytest uses strict marker validation. Add any new marker to `pyproject.toml`
before using it.

### Golden Slurm submissions

`tests/execution/test_slurm_goldens.py` submits maintained workflows through the
direct Slurm engine to a recording SSH tunnel. It pins what NVFlow would run on a
cluster: every remote command, each submitted sbatch script with the command
scripts it runs, the number of SSH connections and the submission receipt. A
change to any of them fails the test with a diff. When the change is
intended, rewrite the goldens and review their diff with the change:

```bash
NVFLOW_UPDATE_GOLDENS=1 uv run pytest tests/execution/test_slurm_goldens.py -m requires_nemo
```

### Fixtures

Use fixtures for common setup:

```python
@pytest.fixture
def sample_data():
    return {"key": "value"}

def test_with_fixture(sample_data):
    assert sample_data["key"] == "value"
```

## Test Coverage

Coverage identifies untested behavior but is not a substitute for contract,
snapshot, and boundary assertions. View the generated report:
```bash
uv run pytest
# Open htmlcov/index.html in browser
```

## Continuous Integration

CI separates lightweight and full-dependency lanes. Pre-commit runs formatting,
linting, type checking, license checks, and dependency-policy validation.
