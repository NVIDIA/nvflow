# Contributing to NVFlow

Thank you for your interest in contributing to NVFlow.

## Signing Your Work

We require that all contributors **sign off** on their commits. This certifies that the contribution is your original work, or that you have the right to submit it under the same license (or a compatible license).

**Any contribution that contains commits that are not signed off will not be accepted.**

### How to sign off

Use the `--signoff` (or `-s`) option when committing your changes:

```bash
git commit -s -m "Add cool feature."
```

This will append a line to your commit message, for example:

```
Signed-off-by: Your Name <your.email@example.com>
```

### Full text of the Developer Certificate of Origin (DCO)

The sign-off certifies compliance with the Developer Certificate of Origin (DCO). Full text: [https://developercertificate.org/](https://developercertificate.org/)

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
1 Letterman Drive
Suite D4700
San Francisco, CA, 94129

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I have
    the right to submit it under the open source license indicated in
    the file; or

(b) The contribution is based upon previous work that, to the best of
    my knowledge, is covered under an appropriate open source license
    and I have the right under that license to submit that work with
    modifications, whether created in whole or in part by me, under
    the same open source license (unless I am permitted to submit under
    a different license), as indicated in the file; or

(c) The contribution was provided directly to me by some other person
    who certified (a), (b) or (c) and I have not modified it.

(d) I understand and agree that this project and the contribution are
    public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

## Proposing Major Changes

Discuss a significant change in an RFC issue before opening a pull request. See [Requests for comments](docs/rfcs/README.md).

## Pull Requests

Development happens on GitHub: every change is a pull request into `main`.

1. Create a branch from `main`. Members of the `nvflow-dev` team push branches to this repository; everyone else works from a fork.
2. Commit with a sign-off (`git commit -s`). The DCO check fails on any commit without one.
3. Open the PR into `main` and fill in the PR template. Title it in Conventional Commit style, such as `fix(cli): keep plan output redacted`; PRs are squash-merged, so the title becomes the commit title on `main`.
4. Keep work in progress as a draft. The checks run on every push, drafts included; the AI review waits until you mark the PR ready.
5. Wait for the checks: Lint check, Secrets detector, Test, DCO, and PR title. Workflows for PRs from outside contributors wait until a maintainer approves them.
6. Read the AI review. It runs when a PR from a branch of this repository is opened or marked ready. After you push fixes, anyone with write access can comment `/review` to have the new commits checked against the earlier findings, or `/review full` for a fresh review. An "eyes" reaction on the comment means the review started, and the result arrives a few minutes later as a comment; if it can't run, the workflow replies with why. It is advisory: fix each finding, or reply with why it does not apply. It does not run on drafts or on PRs from forks.
7. Get an approval from a member of `nvflow-dev`, then merge or turn on auto-merge. Any `nvflow-dev` member can merge an approved PR whose checks pass.

### Moving a branch from GitLab

GitLab `dev` is frozen at the same files GitHub `main` started from. This repository is public, and once you push, the branch's files and commit messages are public too. So before you push, remove anything internal from the changes, such as internal hostnames, paths, links, or unreleased model names, and squash the branch into one signed-off commit with a clean message.

To move an open GitLab branch, bring it up to date with GitLab `dev`, replay its changes onto GitHub `main`, and squash them:

```bash
git remote add github https://github.com/NVIDIA/nvflow.git
git fetch github main
git fetch origin dev
git rebase origin/dev my-branch
git rebase --onto github/main origin/dev my-branch
git diff github/main          # check the changes for internal content
git reset --soft github/main
git commit -s -m "feat(scope): what the branch does"
git push github my-branch     # or push to your fork
```

Then open the PR on GitHub.

## Code and Documentation

- Follow existing code style and conventions in the project. [AGENTS.md](AGENTS.md) describes them for AI assistants and the AI review.
- Before submitting, run the checks CI runs. With the README's [contributor setup](README.md#1-install-the-local-cli) installed, `uv run pre-commit run --all-files` runs the linters.
- `scripts/run_ci_test_lane.sh minimal` runs the tests that need no NeMo-Skills, NeMo-Run, or Torch, and `scripts/run_ci_test_lane.sh nemo` runs those that need only NeMo-Run, without NeMo-Skills, then every NeMo test again in the finance project's environment, which still installs NeMo-Skills. The `minimal` lane leaves only its CI dependencies installed, so rerun the contributor setup after it.
- Update documentation if you change behavior or add features.

## Dependency Updates

NVFlow's runtime and CI tooling dependencies share one `uv.lock`; do not create
a second CI requirements lock. Each project in `projects/` keeps its own
`uv.lock`, for this checkout's NVFlow, and repeats NVFlow's overrides and
constraints; relock the projects with `uv lock --project projects/<name>` when
NVFlow's dependencies, extras or dependency groups change. Prefer a narrow
update so unrelated packages stay fixed:

```bash
uv lock --upgrade-package <package>
uv lock --check
```

Commit `pyproject.toml` and `uv.lock` together, and check that the update adds
no fixable HIGH or CRITICAL vulnerabilities. CI does not run this scan on PRs;
it scans `main` weekly and blocks a release with such findings. Run it yourself:

```bash
trivy fs --scanners vuln --include-dev-deps --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 .
```

New or updated third-party dependencies also require the license review under
[Third-Party Code](#third-party-code).

## License

By contributing, you agree that your contributions will be licensed under the same license as the project: the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full text.

## Third-Party Code

If your contribution adds or updates a third-party dependency, make sure its license is compatible with Apache 2.0 and record it in [`LICENSES/THIRD_PARTY_SW_LICENSE_INFO.md`](LICENSES/THIRD_PARTY_SW_LICENSE_INFO.md).
