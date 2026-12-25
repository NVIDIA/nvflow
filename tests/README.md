# Tests

This directory contains platform contract and cross-project integration tests.
Project-owned behavior is tested beside each maintained project under
`projects/<name>/tests/`.

## Running Tests

```bash
# Platform and recipe suite, without the tests that need NeMo-Skills
uv run pytest -m "not requires_nemo_skills"

# Every NeMo test, in the finance project's environment, which installs NeMo-Skills
uv run --project projects/finance --group ci pytest -m "requires_nemo or requires_nemo_skills"

# Lightweight tests that do not require the NeMo dependency stack
uv run pytest -m "not requires_nemo and not requires_nemo_skills"

# Parallel execution
uv run pytest -n auto -m "not requires_nemo_skills"

# One test module
uv run pytest tests/test_core.py

# Run with coverage
uv run pytest --cov=nvflow --cov-report=html -m "not requires_nemo_skills"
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
its deprecated generation API, also use `requires_nemo_skills`:

```python
@pytest.mark.requires_nemo
def test_workflow_plan():
    ...
```

The `nemo` CI lane runs `-m "requires_nemo and not requires_nemo_skills"` in
NVFlow's own environment, which has no NeMo-Skills, then every test marked
`requires_nemo` or `requires_nemo_skills` in the finance project's environment,
from its lock, which still installs NeMo-Skills. To run the first pass in an environment that
has NeMo-Skills, set `NVFLOW_TEST_UNINSTALLED=nemo_skills`, which makes importing
it fail while its package metadata stays visible.

Pytest uses strict marker validation. Add any new marker to `pyproject.toml`
before using it.

### Golden Slurm submissions

`tests/execution/test_slurm_goldens.py` submits maintained workflows through the
direct Slurm engine to a recording SSH tunnel. It pins what NVFlow would run on a
cluster: every remote command, each submitted sbatch script with the command
scripts it runs, the number of SSH connections and the submission receipt. A
change to any of them fails the test with a diff. When the change is
intended, rewrite the goldens in the finance project's environment, which
installs the NeMo-Skills two of the cases still need, and review their diff
with the change:

```bash
NVFLOW_UPDATE_GOLDENS=1 uv run --project projects/finance --group ci pytest tests/execution/test_slurm_goldens.py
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
uv run pytest -m "not requires_nemo_skills"
# Open htmlcov/index.html in browser
```

## Continuous Integration

CI separates lightweight and full-dependency lanes. Pre-commit runs formatting,
linting, type checking, and license checks.
