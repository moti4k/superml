# Contributing to SuperML

[Report an issue](https://github.com/moti4k/superml/issues) or propose a change with a small reproducible example. Include the skill or command, Python and host versions, expected outcome and observed behavior. Keep credentials, private prompts, restricted datasets and fitted models out of issues and commits.

## What makes a useful contribution?

- **Method or paper.** Give the primary source and a precise locator, the comparator, data requirements, failure modes and a test that could disprove the proposed transfer. See the [research index](benchmarks/campaign/RESEARCH-INDEX.md).
- **Competition solution.** Identify the contest, split, team and ranking evidence. Trace inputs through evaluation and inference. Mark inferred steps, unsuccessful ideas and unresolved dependencies. See the [competition protocol](benchmarks/campaign/README.md).
- **Runner or adapter.** Add a small contract and deterministic tests covering the split, budget, train-only preprocessing, export replay and invalid inputs. Use a held panel to measure model changes.
- **Skill.** Submit one behavior change with a discriminating case. Run the [paired review protocol](benchmarks/kaggle/README.md) with your own model account when appropriate. Keep the rubric and arm assignment hidden from the reviewer.

## Share changes through a pull request

Start a branch from the latest `main` for each independent change. Commit and push at meaningful checkpoints so reviewers can follow the work. Open a draft pull request if tests or experiments are still running. Push follow-up commits to the same branch and update the description when results arrive.

Use the [pull request template](.github/pull_request_template.md) to explain the change and how to verify it. For a model comparison, include the control, candidate, metric direction, evaluation split and compute cost. For documentation or maintenance, omit the experiment section.

## Verify locally

Activate the [Python 3.12 environment](README.md#run-a-real-experiment) and run from the repository root.

```bash
bash scripts/check.sh
```

The offline check verifies the generated files, published summaries and historical planning receipts. It runs the CPU demo twice, checks the selected recipe, then runs the system and campaign suites. Vision and tensor loss tests require the optional `ml_system/requirements-vision.txt` packages. The [GitHub workflow](.github/workflows/checks.yml) uses the core environment on repositories with Actions enabled.

If skill metadata changes, use `bash scripts/publish.sh` to regenerate the README table, Gemini context and Cursor manifest. Review the diff before committing. `bash scripts/publish.sh --check` verifies them without modifying your checkout.

Use [full reference verification](BENCHMARKS.md#reproduce) for changes to MLE-bench summaries. Keep the raw external downloads outside the repository. When a comparison fails, preserve the observation and explain whether the change was rejected or remains experimental.
