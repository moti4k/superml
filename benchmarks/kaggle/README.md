# Kaggle solution review benchmark

Each case gives the reviewer a short, source-linked evidence packet prepared from an author write-up or organizer report. Both arms receive the same packet and task. One arm also receives local SuperML skills. The case rubric and arm assignment are held back from the reviewer.

```bash
python3 benchmarks/kaggle/run.py --model gpt-6.2-sol --output /tmp/superml-kaggle-review
```

The runner uses the installed, authenticated Codex CLI. It starts an ephemeral read-only session per arm, disables web search, and writes the two reviews under randomized A/B labels. `--case` selects specific cases. Read the A/B files before opening `unblind.json`.

Grade each of the four criteria in [cases.json](cases.json) on a 0–2 scale. Use 0 for absent or materially incorrect, 1 for partial, and 2 for complete and correct. Record the observed omission or error that drove any deduction. Keep failures and timings. If either arm fails, leave that pair out of comparisons and report the failure.

This suite measures the quality of source interpretation and experiment design with evidence already supplied. A separate data replay is needed to reproduce competition scores or measure model improvements. Source retrieval and automatic skill discovery require different evaluations.

[Initial analysis and pilot results](RESULTS.md)

## Refine the competition skill

```bash
python3 benchmarks/kaggle/refine.py --model gpt-6.2-sol --output /tmp/superml-refine
```

The runner first checks the incumbent on development cases. It asks for one generalizable edit based on that feedback and evaluates the proposal against the incumbent. A drop on any case, a critical error, or an insufficient total improvement stops that proposal. Up to `--rounds` proposals can use development feedback.

After a development pass, the runner records the candidate hash and opens confirmation once. It grades the same response pair in both display orders and stops whether the candidate passes or fails. `--judge-model` can select an independent judge. Review model scores against the rubric and source packet before adopting any changes. The runner writes candidates to the output directory so you can inspect the complete diff before replacing the installed skill.

Use `--candidate /path/to/SKILL.md` to test one prewritten revision through the same gate.

New runs should reserve new confirmation cases. The bundled split is an example and its published cases are development evidence for future releases.

[Source catalog and reusable experiment patterns](PATTERNS.md)

[Refinement decisions and saved runs](REFINEMENT.md)
