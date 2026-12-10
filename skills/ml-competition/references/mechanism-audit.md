# From a ranked solution to a testable change

Read this when a competition has an unfamiliar data type, a strong baseline stops improving, or an experiment is supposed to improve SuperML across tasks.

## Capture what the sources establish

- Freeze a plan before opening eligible reference solutions. Record its independent data split, baseline, model inputs, intermediate representations, score computation, and compute envelope.
- Compare several ranked teams. Locate each mechanism in runnable code, a pinned notebook cell, or an author report. Record whether a mechanism is used in the final demonstrated path, merely configurable, or described in the report. Record any missing parts.
- Connect the data and model blocks according to their functional dependencies. For example, a tree stack trained on out-of-fold video scores has different data requirements from a tree trained only on sensor features with a mean score at inference.
- Record official ranks, exact population and metric. Count technique matches separately from the numerical outcome. An unobservable score leaves a rank unknown.
- Register one changed feature or dependency at a time where feasible. Match the rest of the recipe, include a cheap control, and state what result would change the default.

## Route by the current failure mode

| Observation | Cheap measurement | Next head-to-head |
|---|---|---|
| Relevant answers seldom appear in the candidate pool | Recall@K and oracle final metric for each K, including rare or new labels | Increase candidate recall via sparse/dense fusion, trainable retrieval, or data coverage. Fix the downstream scorer |
| Relevant answers appear but rank low | Actual and oracle ranking quality on the same candidates, distribution of errors by query | Compare lexical order, pointwise and listwise scores with the pool and evaluation held fixed |
| Easy negatives dominate video/sensor event data | Positive recall, rejected fraction, compute at candidate thresholds and full-population final score | Ungated control, geometric gate, calibrated learned gate |
| Many detected objects surround the target | Slice by number of objects and occlusion, then compare identical target crops | Crop alone versus crop with explicit target masks or object identities |
| Modalities fail on different examples | Per-source errors, missing-view slices and calibration on held groups | Equal averaging versus a small stack fitted only on out-of-fold predictions |
| Validation and leaderboard diverge | Split audit, metric agreement, case-level rank stability and error by domain | Compare group/time/domain splits on common held cases. Limit public tuning |
| Two proposals use the same named method | Compare input availability, fit population, fit order and accumulated dependencies | Ablate the changed input or dependency before changing model size |

Hard-negative sampling changes the conditional distribution of negative examples. Keep a lexical or simple retrieval control. A reproduced supervised trial with a fixed 50-item shortlist and logistic reranker found lower nDCG@10 for selecting only the five nearest available negatives on both SciFact and FiQA. Random negatives came from the same shortlist. This limits that reranking recipe. The effect of alternate mixtures and representation training needs fresh evidence.

## Carry forward evidence

Record positive, neutral and negative comparisons with a hash of the recipe and evaluation population. Treat a bundled winning architecture as a source of hypotheses. Promote operation changes only after matched confirmation on independent tasks. Record execution time, resource use and the failure conditions alongside the measured gain.
