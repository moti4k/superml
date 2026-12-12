# SuperML field guide

[Home](README.md) · [Benchmarks](BENCHMARKS.md) · [Core runner](benchmarks/system/README.md) · [Research](benchmarks/campaign/README.md)

Start with the task and the cost of a wrong answer. Ask your agent to write down the prediction unit, decision time, target, allowed inputs, metric, baseline and budget. If a number can change the decision, capture how to recompute it.

## Agent integrations

| Host | Setup | First request |
| --- | --- | --- |
| Codex | [Link skills](.codex/INSTALL.md) to one project or all projects | `$using-superml` followed by the brief |
| Claude Code | [Marketplace commands](README.md#add-superml-to-your-agent) or `claude --plugin-dir /absolute/path/to/superml` | `/superml:ml-plan` followed by the brief |
| OpenCode | [Local plugin and skills](.opencode/INSTALL.md) | Request `ml-competition` |
| Cursor | [Local plugin manifest](.cursor-plugin/plugin.json) | Start with `using-superml` |
| Gemini CLI | [Extension manifest](gemini-extension.json) and [skill list](integrations/GEMINI.md) | Name the skill in your request |

The primary integrations are Codex and Claude Code. The others have configuration files and have not received the same release checks. Claude loads the router through a [session hook](hooks/hooks.json) and includes [ml-expert](agents/ml-expert.md). See the host documentation for [Codex skill discovery](https://developers.openai.com/codex/skills) and [Claude Code plugins](https://code.claude.com/docs/en/plugins).

The skills work with an existing codebase. To run the included Python tools, keep a local checkout, install the [core packages](README.md#run-a-real-experiment) and tell your agent its location. Run the commands below from that checkout. The default CLI never starts a paid agent session. Live review and refinement scripts use the account configured in the corresponding host.

## Choose a workflow

| Decision | Skill | Output to request |
| --- | --- | --- |
| Where to start | [using-superml](skills/using-superml/SKILL.md) | Route the request using the evaluator, constraints and past runs. |
| What the evidence says | [ml-research](skills/ml-research/SKILL.md) | A source, comparator, mechanism, uncertainty and cheapest transfer test for each idea. |
| What a top team actually implemented | [ml-competition](skills/ml-competition/SKILL.md) | A dependency graph with code locations, missing steps and alternatives that failed. |
| How to evaluate | [ml-plan](skills/ml-plan/SKILL.md) | A split, inference-time schema, primary metric, budget and stop rule. |
| What can silently break | [ml-verify](skills/ml-verify/SKILL.md) | Hand-checked metric, leakage probes, train–serve checks and restoration test. |
| What failed | [ml-debug](skills/ml-debug/SKILL.md) | A minimal reproducer and a check that distinguishes competing explanations. |
| What happened | [ml-experiment](skills/ml-experiment/SKILL.md) | A preregistered comparison followed by observed results and scope. |
| What to run next | [ml-iterate](skills/ml-iterate/SKILL.md) | A ranked shortlist, including the option to keep the control. |

For a language-model fine-tune, ask for a tokenizer and loss-mask audit, a tiny overfit check and an export test in your serving engine. For a RAG application, measure retrieval recall before changing generation. For an inference optimization, compare latency at a fixed batch size and quality threshold. These workflows use the code and infrastructure in your project.

## Your first dataset

Use `python -m superml --help` for all commands. Start with the [demo contract](benchmarks/system/workflow-demo.json). For your own CSV, copy the contract to a new file, set the target and feature allowlist, and choose a split appropriate for deployment. For example, save this as `retention.json` for a dataset with repeated customers and binary labels 0 and 1.

```json
{
  "task": {
    "name": "retention",
    "target": "retained",
    "metric": "auc",
    "split": "group",
    "group": "customer_id",
    "features": ["plan", "tenure", "support_requests"],
    "categorical": ["plan"]
  },
  "research": {
    "provider": "local",
    "contest": "retention",
    "description": "Predict retention for unseen customers from activity before renewal."
  },
  "search": {
    "seed": 42,
    "folds": 3,
    "slots": 3,
    "finalists": 2,
    "policy": "neutral",
    "max_fits": 12
  }
}
```

```bash
python -m superml run .superml-runs/retention --contract retention.json --csv customers.csv
python -m superml audit .superml-runs/retention
```

Use a distinct directory for a different contract, input file or protection mode. Repeating the same command reuses completed fits. Failed attempts consume the registered fit budget. For predictions on a separate input file, `fit` accepts **only the inner `task` object** as `task.json` and produces a trusted local artifact.

```bash
python -m superml fit task.json customers.csv .superml-runs/local-model
python -m superml predict .superml-runs/local-model/model.joblib incoming.csv predictions.csv
```

### What to inspect

| Output of a standard `run` | Question |
| --- | --- |
| `search/research.json` | Which sources and capabilities informed the plan? |
| `search/plan.json` and `search/attempts/` | Which fits were scheduled and how much budget was used? |
| `search/selection.json` | Which single model or blend won on development predictions? |
| `result.json` | Did the selected model beat its control on held rows? Did its exported predictions match? |

The CSV runner supports IID, group and time splits. For ordered data set `time` to the ordering column and `gap` to the number of distinct time units to leave out before the next block. Check label availability separately. Classification metrics include accuracy, ROC AUC, average precision, F1 and log loss. Regression includes RMSE, RMSLE and log RMSE. The [task implementation](ml_system/task.py) defines aggregation, expected labels and allowed target ranges.

## Choose an adapter

| Input and goal | Entry point | Scope and example |
| --- | --- | --- |
| Labeled CSV | `run RUN --contract SPEC --csv FILE` | [Evaluation and resumption](benchmarks/system/README.md#run-or-resume-from-one-contract) |
| Tabular fitting and scoring new rows | `fit` and `predict` | [Single-task runs](benchmarks/system/README.md#installation-and-single-task-runs) |
| Train, test and submission template | `submission run RUN TRAIN TEST TEMPLATE --contract SPEC` | [Text plus numeric example](benchmarks/campaign/PIZZA.md#run-on-your-own-data). Produces `export/selected.csv`. Upload is a separate action. |
| Document retrieval | `run RUN --contract SPEC --retrieval-data DIR` | [Corpus and queries in Parquet, judgments in TSV](benchmarks/system/README.md#run-a-document-retrieval-contract) |
| Binary image classification | `run RUN --contract SPEC --image-data DIR` | [CSV and ZIP inputs](benchmarks/system/README.md#run-binary-image-classification-from-a-sealed-contract). Install `ml_system/requirements-vision.txt`. |
| Daily history | `forecast run RUN --contract SPEC --csv FILE` | [Single-series forecasts](benchmarks/system/ORIGINS.md) with gap plus horizon up to 35 days |
| Panels, hourly data and market events | [Temporal studies](benchmarks/system/TEMPORAL.md) | Dedicated adapters for M4, ETT and quote replay. Offline studies include fees, delays and inventory constraints. |
| Agent or model evaluation | `benchmarks` | [Paired review totals, held-out results, MLE-bench receipts](BENCHMARKS.md) |

Use `python -m superml` before each entry point. For modalities without an adapter, give the agent your own evaluator and use the same skills to design and verify a local experiment. The [campaign directory](benchmarks/campaign/README.md#other-task-adapters) also includes specialized research code for interactive environments, simulation and search.

## Research and iteration

Start with [experiment cards](benchmarks/campaign/IDEA-LOOKUP.md), then look up implementation details and local counterexamples. These commands use the bundled snapshot.

```bash
python -m superml brief "forecast with trend and seasonality" --source paper
python -m superml index search "masked loss for output with partial labels" \
  --available multiple-targets --available partially-observed-targets
python -m superml index method training:observed-target-masked-loss
python -m superml index pipeline neurips-open-polymer-prediction-2025 3
python -m superml evidence "hourly forecasting weekly residual"
python -m superml evidence --verify
```

The index searches 3,269 registered contests. The [coverage report](benchmarks/campaign/RESEARCH-INDEX.md#evidence-and-coverage) distinguishes fully reviewed graphs from 2,166 partial source records and raw catalogue entries. A static call can show that a function appears in code. Only a matched experiment can measure its contribution. The [temporal review](benchmarks/campaign/TEMPORAL-REVIEW.md) and 17 local comparisons add failures and conditions for reuse.

For a blind evaluation, use the [frozen-plan protocol](benchmarks/campaign/README.md#plan-first-analyze-competitors-after-the-freeze) before reading solutions. Use `index search --exclude CONTEST` for source-filtered search. The quick `brief` command searches all cards. Neither a filter nor a new split removes prior knowledge from a model.

For skill development, start with the [paired review cases](benchmarks/kaggle/README.md), then use the [confirmation protocol](benchmarks/kaggle/REFINEMENT.md). The optional [Claude refinement tool](self-refine/README.md) can edit skills and consume model quota. Review changes in a disposable checkout before adopting them. An answer-quality gain still needs an independent prediction benchmark.

## Data boundaries

- In `run`, development controls selection. The grader sees held labels after export verification. Keep any additional copies of held data outside training and specify `--hide-held-copy PATH` where needed.
- The standard workflow's `auto` mode selects the macOS sandbox when available. On Linux, request `--isolation linux` to require Bubblewrap and user/network namespaces. `phases` provides process separation with your existing permissions. Linux automatic mode also uses phases. Check the actual mode in the report. Specialized temporal and submission runs have their own stricter prerequisites.
- Keep source data, logs and fitted models private. Only load joblib artifacts that you created or explicitly trust. A checksum detects changes and cannot make untrusted executable content safe.
- Once an outcome influences another model choice, record it as development evidence. Use fresh confirmation cases to support a new claim.

See [contributing](CONTRIBUTING.md) to add a check, adapter or reproducible counterexample.
