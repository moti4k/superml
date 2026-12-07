# Kaggle solution review benchmark

Each case gives the reviewer a short, source-linked evidence packet prepared from an author write-up or organizer report. Both arms receive the same packet and task. One arm also receives local SuperML skills. The case rubric and arm assignment are held back from the reviewer.

```bash
python3 benchmarks/kaggle/run.py --model gpt-6.2-sol --output /tmp/superml-kaggle-review
```

The runner uses the installed, authenticated Codex CLI. It starts an ephemeral read-only session per arm, disables web search, and writes the two reviews under randomized A/B labels. `--case` selects specific cases. Read the A/B files before opening `unblind.json`.

Grade each of the four criteria in [cases.json](cases.json) on a 0–2 scale. Use 0 for absent or materially incorrect, 1 for partial, and 2 for complete and correct. Record the observed omission or error that drove any deduction. Keep failures and timings. If either arm fails, leave that pair out of comparisons and report the failure.

This suite measures the quality of source interpretation and experiment design with evidence already supplied. A separate data replay is needed to reproduce competition scores or measure model improvements. Source retrieval and automatic skill discovery require different evaluations.

[Initial analysis and pilot results](RESULTS.md)
