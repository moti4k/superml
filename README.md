# SuperML

SuperML gives coding agents workflows for researching, planning, verifying, debugging, and improving ML systems. It uses project evidence and primary sources available to the agent.

Try the offline idea lookup from a checkout. It uses the data capabilities you declare to explain which experiments are ready to try and which need more evidence.

```bash
python -m ml_system.campaign.ideas \
  --text 'Forecast store demand with promotion schedules and recent sales history' \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 3
```

Each suggestion links to its evidence and proposes a test. The benchmark records where those suggestions helped, tied or regressed under a fixed search budget. [Idea lookup](benchmarks/campaign/IDEA-LOOKUP.md) · [Measured search policies](benchmarks/system/RESULTS.md#c23--one-executable-idea-at-a-fixed-screening-budget)

## Install

- **Codex** — [install the skills](.codex/INSTALL.md).
- **Claude Code** — run `/plugin marketplace add moti4k/superml`, then `/plugin install superml@superml`. You can also use `claude --plugin-dir /path/to/superml` from a local checkout.
- **OpenCode** — [install from a local checkout](.opencode/INSTALL.md).
- **Cursor** — use the [plugin manifest](.cursor-plugin/plugin.json) with a local checkout.
- **Gemini CLI** — use the [extension manifest](gemini-extension.json) with a local checkout.

## Skills

<!-- BEGIN_SKILLS_TABLE -->
| Skill | Description |
|-------|-------------|
| [ml-competition](skills/ml-competition/SKILL.md) | Analyze a competition solution, audit its evidence, and turn promising techniques into controlled ML experiments. |
| [ml-debug](skills/ml-debug/SKILL.md) | Diagnose ML failures, regressions, and silent data or configuration errors using discriminating checks. |
| [ml-experiment](skills/ml-experiment/SKILL.md) | Use when starting, logging, or reviewing ML experiments — maintains a persistent experiment journal with hypotheses, results, and learnings across sessions |
| [ml-iterate](skills/ml-iterate/SKILL.md) | Rank the next ML experiments from prior results, uncertainty, and deployment constraints. |
| [ml-plan](skills/ml-plan/SKILL.md) | Design ML training and deployment workflows with explicit data boundaries, checks, and resource limits. |
| [ml-research](skills/ml-research/SKILL.md) | Research ML techniques and compare approaches using primary sources and project evidence. |
| [ml-verify](skills/ml-verify/SKILL.md) | Verify ML code, loss math, configurations, evaluation, and inference before expensive runs. |
| [using-superml](skills/using-superml/SKILL.md) | Route ML research, planning, verification, debugging, iteration, and experiment logging to the appropriate SuperML skill. |
<!-- END_SKILLS_TABLE -->

## Run an ML experiment

Run the bundled offline example from a checkout with Python 3.12. It uses the regression dataset shipped with scikit-learn and produces a model, matched control and independently graded report.

```bash
python3.12 -m venv /tmp/superml-venv
/tmp/superml-venv/bin/python -m pip install -r ml_system/requirements.txt
/tmp/superml-venv/bin/python -m benchmarks.system.workflow_demo /tmp/superml-demo
```

For your own data, supply a [task contract](benchmarks/system/workflow-demo.json) and a CSV.

```bash
/tmp/superml-venv/bin/python -m ml_system.workflow /tmp/superml-my-run \
  --contract task.json --csv data.csv
```

Open `result.json` in the run directory to see the held score, control, paired interval, fit budget, timing and export verification. Running the same command again checks the same artifacts and reuses finished fits. The macOS sandbox and the opt-in Linux Bubblewrap backend probe denial of source data, held targets and host network access during fit and export verification. On Linux, pass `--isolation linux`. Automatic mode on Linux uses separate processes. [Workflow and replay instructions](benchmarks/system/README.md#run-or-resume-from-one-contract)

For document retrieval, the same command takes a contract that pins the corpus, queries and judgments. It screens rankers using development queries, verifies the exported rankings, then evaluates held queries with a lexical or externally supplied candidate-order control. [Retrieval contract and commands](benchmarks/system/README.md#run-a-document-retrieval-contract)

The [offline ML system](benchmarks/system/README.md) takes a task contract and CSV through profiling, hypothesis screening, fold-local preprocessing, model and ensemble selection, and held-out evaluation. It saves the selected model and an auditable record of how it was chosen. The [sealed workflow](benchmarks/campaign/README.md#sealed-execution-from-one-contract) adds a fit-attempt budget, checkpoint resume and a separate grader.

The [research index](benchmarks/campaign/RESEARCH-INDEX.md) connects applicability guides, ranked-solution pipelines, scientific comparisons, source locations and registered transfer experiments. SuperML records relevant guides and the index hash in `search/research.json`.

The [decade-wide index](benchmarks/system/README.md#historical-competition-index) searches competition solutions by modality, stage, rank and reported outcome. See the [numerical benchmark](benchmarks/system/RESULTS.md) and [research notes](benchmarks/system/RESEARCH.md) for measured results and comparisons with other systems.

The [competition campaign](benchmarks/campaign/README.md) freezes recent tasks before reviewing participant solutions, indexes notebook and repository evidence, runs staged model searches, and verifies that score and rank comparisons use compatible tests.

The [market evaluation track](benchmarks/system/MARKET-REPLAY.md) uses held chronological windows. It checks crypto return forecasts, hypothetical execution and binary market calibration with venue-specific controls. The [MLE-bench experiments](benchmarks/campaign/MLE-BENCH.md) report results on verified official task splits.

## Competition research

Use the [idea lookup](benchmarks/campaign/IDEA-LOOKUP.md) to turn a task brief and data capabilities into experiments with explicit prerequisites and source evidence. See [six M5 solution graphs](benchmarks/campaign/M5-NOTEBOOK-AUDIT.md) and a controlled transfer test on bike demand.

Ask SuperML to review a solution or ablation. The competition workflow extracts validation, data preparation, models, failed alternatives, and deployment assumptions. It turns transferable mechanisms into matched experiments with explicit decision criteria.

The [competition casebook](benchmarks/kaggle/PATTERNS.md) maps author decisions to transfer checks. The [self-improvement cycle](benchmarks/kaggle/README.md#refine-the-competition-skill) tests candidate skill revisions on development cases and a separate confirmation set.

The [Kaggle review benchmark](benchmarks/kaggle/README.md) runs the same model with and without SuperML instructions on author-reported solutions. It measures the quality of analysis. The [historical task results](TESTED_TASKS.md) describe the imported release.

SuperML is maintained at [moti4k/superml](https://github.com/moti4k/superml) under [Apache-2.0](LICENSE). The [source snapshot record](SOURCE_SNAPSHOT.json) documents its origin.
