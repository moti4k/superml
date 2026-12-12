<p align="center">
  <img src="assets/header.svg" width="100%" alt="SuperML — ML engineering for Codex and Claude Code">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="GUIDE.md">Field guide</a> ·
  <a href="BENCHMARKS.md">Benchmarks</a> ·
  <a href="benchmarks/campaign/RESEARCH-INDEX.md">Research index</a> ·
  <a href="README.ru.md">По-русски</a>
</p>

# SuperML

**An ML/AI engineering harness for Codex and Claude Code.** Give your agent a task, data boundaries and a compute budget. SuperML helps it find a defensible baseline, test a hypothesis, check for leakage and show whether the exported model still works on unseen data.

Use the **eight agent skills** with your own stack, from forecasting and computer vision to retrieval, fine-tuning and inference. For supported tasks, the **Python runner** also trains models, records fit attempts, freezes selection and checks exported predictions before scoring.

> **Example request**
> “Predict demand 28 days ahead. Promotion data arrives late. Check what we know on each forecast date, compare two approaches with a seasonal baseline, and show me the weeks where the winner loses.”

## Quickstart

### Add SuperML to your agent

**Codex** · Link the skills to one project. Substitute the absolute path of your project. Keep the checkout in place.

```bash
git clone https://github.com/moti4k/superml.git
cd superml
python3.12 -m superml codex --project /path/to/your-project
```

Open the project in Codex and start with `$superml:using-superml` or `$superml:ml-verify`. [Global install and removal](.codex/INSTALL.md)

**Claude Code** · Run these commands in the Claude Code session.

```text
/plugin marketplace add moti4k/superml
/plugin install superml@superml
/reload-plugins
```

Try `/superml:ml-plan` with your task description. For a local checkout, start `claude --plugin-dir /absolute/path/to/superml`. [Local setup and other editors](GUIDE.md#agent-integrations)

### Try it without an agent

Run from the checkout. The brief command works with Python 3.12 and the standard library. No API key, account or dataset download is required.

```bash
python3.12 -m superml brief "Forecast store demand from recent sales history" \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 1
```

| Result | Reason | What to try |
| --- | --- | --- |
| Ready | Historical sales are available | Compare lagged and rolling features with the same model without them. |
| Check first | Product hierarchy is unspecified | Confirm membership before reconciling aggregate forecasts. |
| Blocked | Future schedules are unavailable | Keep future promotion values out of the model. |

Each proposal includes its control, scope and links to the original evidence. Use `--source paper` to restrict the search to research papers or `--json` to feed another tool.

### Run a real experiment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m superml doctor
python -m superml demo .superml-runs/demo
python -m superml audit .superml-runs/demo/run
```

This CPU example uses an included scikit-learn dataset. In our run, the selected model **tied the control at 53.2042 RMSE** on 111 held rows. Both exported models reproduced their predictions exactly. Repeat the demo to verify the result without repeating its eight fits. Open `.superml-runs/demo/run/result.json` for the score, paired interval, timing and isolation mode.

[Use your own CSV](GUIDE.md#your-first-dataset) · [Task contracts](GUIDE.md#choose-an-adapter) · [Isolation and trusted models](GUIDE.md#data-boundaries)

## What changes with SuperML?

| Evaluation | Reference | With SuperML | What was measured |
| --- | ---: | ---: | --- |
| [Codex](BENCHMARKS.md#agent-reviews) | 21/24 | **23/24** | Three paired solution reviews, one blind reviewer |
| [Claude Code](BENCHMARKS.md#agent-reviews) | 282/510 | **450/510** | Historical snapshot, 34 ML and agent prompts, model judges |
| [Linear model](BENCHMARKS.md#model-search) | 1 win | **13 wins** | Seven datasets, two seeds, same held rows |
| [FLAML](BENCHMARKS.md#model-search) | 5 wins | 5 wins | Ten shared comparisons, different search limits |

The first two rows measure response quality. The last two measure trained models. A separate [sensitivity check](benchmarks/system/SKILL-CHOICE.md) found that changing option order erased an early gain. The default search keeps a neutral recipe order.

**MLE-bench v1** · Six of 75 tasks have local pilot results. Insults, NOMAD and Pizza cleared the gold, silver and bronze reference thresholds respectively on all three seeds. SuperML has **no official agent rank**. [Check all six scores, reference positions and seven other systems](BENCHMARKS.md#mle-bench).

## Explore the system

| Start here | What you get |
| --- | --- |
| [Research index](benchmarks/campaign/RESEARCH-INDEX.md) | 507 method guides, 81 testable hypotheses, 45 paper analyses and 146 reviewed ranked solutions across 40 evaluation scopes. |
| [Competition analysis](benchmarks/campaign/README.md) | Freeze a plan before opening solutions. Inspect dependencies in [OTTO](benchmarks/campaign/OTTO-RANKED-GRAPHS.md), [Optiver](benchmarks/campaign/OPTIVER-SOLUTION-GRAPHS.md) and [ECG](benchmarks/campaign/ECG-RANKED-GRAPHS.md). |
| [Training and export](benchmarks/system/README.md) | Grouped, temporal or IID validation, fit limits, fold-local preprocessing, model selection, ensembles and held-out grading. |
| [Forecasts and market research](benchmarks/system/TEMPORAL.md) | Rolling origins, multi-series tests, latency and cost checks. Lower forecast error can still leave no profitable trade. |
| [Competition files](benchmarks/campaign/PIZZA.md) | Refit on allowed rows, validate test IDs and reproduce a local submission file. |
| [Improving the skills](benchmarks/kaggle/README.md#refine-the-competition-skill) | Compare answers on blinded cases, reject regressions and keep confirmation cases separate. |

## Agent skills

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

## Contribute

A useful contribution can start with one failed experiment. Include the task, the competing approaches, what was known at prediction time and the result on the same held rows. [Contribution guide](CONTRIBUTING.md) · [Experiment journal](experiments/journal.md) · [License](LICENSE) · [Source history](SOURCE_SNAPSHOT.json)
