# SuperML system experiment journal

## 2026-12-08 — S01: evidence-guided search

**Status**: PLANNED

**Hypothesis**: A small pool of evidence-guided choices can allocate a fixed hypothesis-screening budget across preprocessing and model families better than a generic order. Source rank and frequency yield leads. Their predictive value has to be tested on a new split.

**Change**: Compare neutral and evidence-guided recipe ordering with the same per-task search budget, split, candidate bank, screening and confirmation rules. Compare both against a fixed baseline and FLAML. Evaluate the selected single and single-or-equal-blend choice from the same fitted predictions.

**Assessment**: Compare paired held-out scores task by task and report the spread of bootstrap differences. Register all recipes and order before accessing the held-out labels. Record speed and technical failures. Use no evaluation competition's own solution in retrieval. The measured comparison tests the combined mechanistic planner and development-data routing.

**Expected outcome**: More held-out wins than losses against the neutral order. Expect calendar encoding to have a plausible effect on chronological demand and the choice of token representation to matter on short messages. These are exploratory predictions. A model-rank association across contests cannot justify automatic promotion.

**Execution note**: The first invocation completed Titanic's local run, then stopped at the House Prices ARFF parser. FLAML's optional dependencies were absent. Rerunning the same split and settings with dependency and parser fixes. The first Titanic outcome remains in the examiner's logs.

**Promotion protocol**: Frozen implementation in benchmarks/system/promotion.json. Guided search needs an independent credible win, no credible regressions, and positive direction on the two transfer tasks. Run seed 137 as a split-sensitivity check. The initial Titanic point estimate already disfavored guided search, so the subsequent protocol is an audit of whether promotion is warranted, not a fully blind study of the first seed.

## 2026-12-08 — S02: two more Kaggle transfer tasks

**Status**: PLANNED

**Hypothesis**: Group-disjoint validation can distinguish transferable row-local features from competition-specific entity memorization. A separate competition text task can test whether short-text representation results from SMS Spam extend to a different target and metric.

**Change**: Apply the registered controls and search budgets to Spaceship Titanic and Disaster Tweets at seeds 42 and 137. For Spaceship, add matched linear and boosted cabin/expense features to the registry. Score unseen travel groups and drop group, passenger and name IDs. For Disaster Tweets, remove nontext fields, group normalized duplicate messages, and use binary F1.

**Expected outcome**: Record separate single and blend results. Improvement in a mechanism requires a matched outside-fit comparison. Any gain from the routing policy must be interpreted alongside all S01 and S02 results. These public archives are familiar tasks, so evidence concerns held-out rows rather than blind competition medal performance.

## 2026-12-08 — S01/S02 measured outcome

**Status**: COMPLETED

The two-seed run completed all seven tasks. Neutral search beat the fixed baseline 13/14 times and tied FLAML 5–5 by head-to-head counts. Guided versus neutral was 6 wins, 6 losses and 2 ties. The predeclared S01 gate rejected a default-policy change; the repeated regression on Amazon and shared-date Bike panel outweighed the inconclusive original transfer checks. S02 measured a positive cabin-and-expense result on both Spaceship splits. See benchmarks/system/RESULTS.md and results.json.

**Learning**: Prioritizing candidate transformations can displace an entire family with complementary errors. Test family budget separately before generalizing across problems.

## 2026-12-10 — S03: reserve model-family coverage

**Status**: PLANNED

**Hypothesis**: Spend the same four screening slots on one additive learner, a randomized-tree learner, a booster, and one profile-guided candidate. This restores diversity that a mechanism-only order sometimes loses while preserving the ability to test useful task-specific features.

**Change**: Compare neutral, guided and model-family reservation with identical candidates, first-fold screening, confirmation and ensemble acceptance rules. Keep previous Amazon, Bike and Spaceship runs as development references. Test on later dates in two task sources absent from S01/S02, Seoul Bike Sharing and Metro Interstate Traffic. In both, weather is available at observation time; the experiment estimates contemporaneous volume and does not model actual advance weather forecasts. Keep identical dates together, and run seeds 42 and 137.

**Promotion criterion**: Require a positive paired interval on both seeds on at least one independent new source and no repeated credible regression against neutral on either new source. If family reservation has the same roster as neutral, the comparison is a reproducibility check with no evidence for superiority. These chronological seeds share the holdout dates.

## 2026-12-10 — S04: profile the columns the recipe actually sees

**Status**: PLANNED

**Hypothesis**: Guided prioritization should use the cardinality of fields visible to the base model. Names and cabin IDs reserved for row-local transformations can inflate the raw cardinality score and displace the very feature experiment for which they were retained.

**Change**: Leave raw profiling in the trace and compute a second cardinality on the base-model input. Use base-model cardinality for priority decisions by default. Keep a raw alternative in the benchmark for reproducing S01–S03. Confirm on Titanic and Spaceship at both seeds with unchanged fit rows, model recipes and search budgets. This is a technical repair and an already inspected panel can establish routing and score sensitivity, not new independent transfer evidence.

**Expected outcome**: Excluded identifier columns must have no effect on base cardinality or candidate priority. Reserving family diversity should still leave a slot for a domain feature if it has highest applicable priority.

## 2026-12-10 — S03 measured outcome

**Status**: COMPLETED

The two-seed run completed five tasks. Family reservation recovered the neutral solutions on Amazon and the original Bike archive. On the fresh sources, it matched neutral in Metro and lost .02775/.02897 RMSLE in Seoul. The promotion gate rejected the policy. Keep it as an opt-in comparison and retain neutral as default.

## 2026-12-10 — S04 measured outcome

**Status**: COMPLETED

The technical correction removed reserved names and cabin IDs from model-routing cardinality, while retaining raw diagnostics. With this fix the family reservation policy tested the cabin/expense recipe and recovered the prior Spaceship gain at both seeds. Guided Titanic also improved on both runs relative to its previous raw-profile version. Family reservation still fell below neutral on Titanic. The routing fix applies by default. Search-policy promotion remains rejected.
