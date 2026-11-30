<!-- Thanks for contributing to NVFlow! Please fill out the sections below. -->

## What does this PR do?

<!-- Briefly describe the change and the motivation. Link any related issue, e.g. "Closes #123", or say why there is none. -->

## Validation

<!-- List the exact commands and checks run against the final diff. -->

## Plan or run evidence

<!-- If the change alters what a workflow plans or submits, include `nvflow plan` output before and after, or a run on a real target. Otherwise write N/A with a reason. -->

## Compatibility

<!-- Describe effects on workflow YAML, the CLI, project contracts, or cluster configs, or state "None". -->

## Checklist

- [ ] I have read the [contributing guidelines](https://github.com/NVIDIA/nvflow/blob/main/CONTRIBUTING.md).
- [ ] The change is focused; unrelated "drive-by" edits are tracked as separate issues/PRs.
- [ ] Tests added or updated and pass locally (`scripts/run_ci_test_lane.sh nemo` and `scripts/run_ci_test_lane.sh minimal`), or N/A for docs-only changes.
- [ ] Documentation added or updated, or N/A with justification.
- [ ] Pre-commit checks pass locally (`uv run pre-commit run --all-files`).
- [ ] New source files include the NVIDIA Apache-2.0 license header.
- [ ] Nothing in the change exposes credentials, internal hostnames or paths, or unreleased model names; this repository is public.
- [ ] All commits have DCO sign-off (`git commit -s`).
