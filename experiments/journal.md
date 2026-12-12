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

## 2026-12-10 — C01: prospective competition selection and code evidence

**Status**: PLANNED

**Hypothesis**: A solver that commits hypotheses before viewing target-contest solutions can generate more testable, deployment-compatible plans when given general engineering checks. Static evidence from multiple author pipelines can later identify concrete transfer candidates with fewer attribution errors than leaderboard-only review.

**Protocol**: Freeze the most recently closed Kaggle competitions with verified final leaderboards and at least ten teams using one Meta Kaggle snapshot. Freeze the task briefs using organizer material. During planning pass anonymous briefs only, disable browsing, reject observed tool calls, and pin the model configuration. Separate retrieval and unblinding. Use the independent grader and final leaderboard only when an appropriate evaluation path exists. Record access blockers and distinguish local out-of-sample scores, solution overlap and verified rank.

**Promotion**: Compare one implementation change at a time against the same strong control and evaluation split. Freeze candidate policy before a new competition-family holdout. Require multiple independent supported transfer wins, with no credible harmful regressions, before changing defaults.

## 2026-12-10 — C02: staged tabular search on official or open source data

**Status**: PLANNED

**Hypothesis**: Compare a native-category boosting baseline against fold-fitted frequency features, row-local aggregates and an additive family. Grow only the best development branch and test a fixed blend with the alternative family. Useful changes should persist when scores are pooled across folds and on an untouched held panel.

**Protocol**: Pin the ZIP and supplied columns. Exclude submission IDs. Remove post-outcome or timing-ambiguous fields explicitly when using independent original sources. Group exactly repeated feature rows and otherwise use stratified folds. Register fitted transforms inside each fold. Compare variants on the same fit rows, use ROC AUC with average precision as an imbalance diagnostic, and freeze one selected recipe before scoring the local holdout. Label results by source: competition train holdout or independent source holdout. No test-score feedback in selection.

**Planned trials**: 31-leaf boosting control, fold-local categorical frequencies, causal row-local calendar or service-rating aggregates when the corresponding inputs are present, and regularized one-hot logistic regression. Round 2 retests the best tree representation with a prespecified larger leaf budget. A fixed 75/25 probability blend is considered only when it improves pooled development AUC and a majority of folds. Use a minimum improvement of 0.0005 to change the incumbent.

## 2026-12-10 — C03: compare XGBoost and label-safe category statistics

**Status**: PLANNED

**Hypothesis**: The blinded Credit Card Fraud plan proposed grouped category risk estimates. A public independent implementation later reported a benefit from fold-fitted target means in a wider pipeline. Test whether hierarchical category interactions help an otherwise unchanged XGBoost model. Separately compare the second model family against the C02 control on identical splits.

**Protocol**: Use only official training labels. Preserve outer and development partitions from C02, the 180,000-row cap and seed 42. Add smoothed statistics for categories and declared pairs. Compute training encodings on disjoint inner folds and inference encodings using only the fitted rows. Keep model parameters equal between the two runs. Freeze the winning recipe using development AUC and majority-fold direction. The repeated local holdout is prior development exposure for the research program.

**Source**: https://github.com/jamesaycheese/kaggle-credit-card-fraud. Its reported score changes are author observations, and some comparisons involve additional data. C03 isolates the encoding within our own XGBoost recipe.

## 2026-12-10 — C04: scaling an unchanged recipe

**Status**: PLANNED

**Hypothesis**: More training rows improve the unchanged 75/25 native LightGBM and logistic blend. Test the scale effect independently of feature selection. Compare the earlier 180,000-row fit with the complete development partition on the same local holdout, then refit the unchanged blend on all labeled training rows solely to generate a submission file.

**Protocol**: Pin the C02 recipe, seed, preprocessing, data source, holdout digest and fixed weights. Score the full-development fit before seeing any test result. The full-data export uses no contest test labels. Retain the prior CSV and record separate training row counts and SHA256 values.

## 2026-12-10 — C05: nonlinear additive risk model

**Status**: PLANNED

**Hypothesis**: Linear raw-feature risk is useful on card transactions. A smooth additive extension can improve ranking without the variance of deeper tree interactions. Model missing values and categorical features as in the linear control.

**Protocol**: Match C02 input and folds. Add fold-fitted cubic spline bases for eligible continuous columns with enough distinct quantiles. Keep raw linear features as a bypass. Compare the existing 75/25 blend to one with the same boosted member and the spline additive member. Select before the reused holdout, require +0.0005 pooled AUC and improvement on at least two folds. Export a full-data candidate only if the challenger clears the gate.

## 2026-12-10 — C01 through C05 outcomes

**C01 completed**: fixed the 10-case cohort from a complete public Meta Kaggle snapshot. Recorded nine source-blind plans and 219 source files indexed across 28 competitions. Access checks established that one authorized competition archive was available for training. The XGBoost target-statistics idea independently appeared in the blind plan and an open implementation, substantiating method overlap only.

**C02 completed**: moved Credit Card Fraud local AUC from .94146 to .94334 with the 75/25 boosted and logistic blend. The independent fraud original favored the linear control over boosting; the original airline table kept LightGBM. The measured maximum on those two sources is unrelated to the competition rank.

**C03 completed**: cross-fitted target means reduced pooled XGBoost development AUC from .94276 to .94239, losing all three folds. Its small local holdout improvement had a paired interval spanning zero. Kept raw XGBoost within the matched comparison.

**C04 completed**: increasing fitting rows from 180,000 to 524,970 raised the frozen blend's local AUC from .94334 to .94523. Exported the reproducible full-data recipe with 699,960 training and 299,984 inference rows.

**C05 completed**: nonlinear splines gave an exploratory .94543 on the reused holdout, with only +.00016 pooled development gain. The policy's threshold kept the existing recipe and its full-fit CSV.

**Public versus final**: the two official boards matched 3,769 team IDs, with zero common top-ten entries. A direct score on the appropriate hidden split remains pending.

## 2026-12-10 — C06: run the simulation modality locally

**Status**: PLANNED

**Hypothesis**: In the official open orbital strategy simulator, prioritize high-production destinations and estimate their future positions from public current state. Evaluate static nearest-first, production-aware static, and production-aware orbital policies. Add one mechanism at a time.

**Protocol**: Pin the public official interpreter files. Keep the environment seed invisible to policies. Compare against the official starters in two- and four-player modes and reverse seats on the same seeds. Use development seeds 100–103 for candidate selection. Freeze the winner before evaluating distinct seeds 200–207, including a fixed, locally implemented static opponent on that panel. Record terminal game outcomes and per-turn runtime. These are local simulation results.

**C06 execution note**: The first smoke import discovered two packaged reference JSON dependencies. The pinned manifest now includes both. A single smoke match verified state and reward handling. The development panel includes both the official starter and the fixed static production policy to reduce saturation against one opponent. This was fixed before any scored panel ran.

## 2026-12-10 — C07: resolve the date-field discrepancy

**Status**: PLANNED

**Hypothesis**: The plain competition submission deadline gives a better match for the requested most recent closed leaderboard cohorts than a model-delivery or administrative cutoff.

**Protocol**: Keep the original frozen cohort and results. Freeze a second cohort on Meta Kaggle DeadlineDate using identical date, team count and verified-final filters. Reuse earlier blind plans for unchanged tasks. Add anonymous contracts for the four new cases before reading participant solutions for those cases. A repeated plan on a different case ID would not count as a new independent result.

## 2026-12-10 — C08: symbolic program search on organizer ARC-AGI-2 data

**Status**: PLANNED

**Hypothesis**: A small compositional vocabulary can solve more tasks than direct geometric transformations alone at a bounded CPU cost. Fit recoloring, geometric transformations, output rescaling and shape operators to each task's demonstrations only.

**Protocol**: Pin the organizer's open dataset. Evaluate ordered program tiers on 120 deterministically sampled public training tasks. Select one search tier before running the official open evaluation directory. Budget two distinct answer attempts per output and report both output-weighted and task-weighted exact match. The open panel is separate from the hidden competition sets.

## 2026-12-10 — C06 through C08 outcomes

**C06 completed**: on its sealed evaluation maps, the orbital policy won 42/48 local matches versus 32/48 for the nearest-first control. The result is evidence about the fixed opponent panel, not Kaggle Elo. The lightweight interpreter wrapper's initial imports needed two additional pinned JSON files from the same commit.

**C07 completed**: preserved the mixed closure freeze and created the newer submission-deadline-only cohort, which replaced four tasks. The corrected cohort reuses six initial plans and adds four new isolated plans. All ten plan-to-task hashes are published.

**C08 completed**: shape and color operators fit two more observed development queries than direct geometry but solved zero open evaluation queries. Record failed transfer. The next solver hypothesis requires object interactions or richer synthesis and an evaluation split insulated from choices informed by this run.

## 2026-12-10 — C09: stratified code corpus expansion

**Status**: PLANNED

**Hypothesis**: Broad coverage by year and contest category provides technique leads that the current featured-winner-heavy corpus misses. Distinct authors and source lineage should remain visible where the competition placement of the actual code is unknown.

**Protocol**: Freeze a round-robin plan from the official catalogue. Search public Python work in the official scoped API, then save at most one code snapshot per contest in the first harvest. Preserve source, hash, version, votes and parent references. Use bounded pacing and stop on provider or access errors. Respect a resumed ledger and never promote votes or a public code score to a final placement. Evaluate code observation counts separately from planned or metadata-only rows.

## 2026-12-10 — C10: prospective rank blending transfer

**Status**: PLANNED

**Hypothesis**: Averaging two model percentiles can reduce differences in output scale under an ordering metric. Test that mechanism against an equal blend of the same model probabilities. Learn the percentile transform from a labeled-source calibration partition without using its labels or the held score distribution.

**Protocol**: Freeze Spambase, Phoneme and Madelon from OpenML as separate confirmation families; test seeds 71 and 283 with matched fit, calibration and evaluation rows. Use the same LightGBM and logistic predictions for both controls and the challenger. Group exact feature duplicates before splitting. Measure ROC AUC with paired resampling by held independent units, and report average precision. The policy requires a positive paired interval on both seeds in at least two families and no credible regression. No model parameters or blend weights change after this registration.

**Sources**: Public Kaggle blend implementations use rank operations. The experiment adapts them to per-row inference via a fit-only empirical distribution and tests the resulting policy independently rather than inferring a gain from public notebook scores.

## 2026-12-10 — C10 outcome and C11: adapt component weights

**C10 completed**: No family confirmed a positive effect. The percentile blend reduced AUC on both Phoneme splits, with both paired intervals below zero. One Spambase seed also showed a regression. Both Madelon intervals crossed zero. A second execution reproduced every held prediction hash.

**C11 hypothesis**: Preserve component score scales and adjust their relative contribution only when calibration AUC gives a clear reason. Match the fixed 75% LightGBM and 25% logistic blend that was selected on previous Fraud development. Choose the tree weight from 0.25, 0.5 and 0.75 only on a separate calibration partition. Keep 0.75 unless the best alternative improves AUC there by at least 0.005. Ties favor 0.75, then 0.5.

**C11 protocol**: Register three previously unused OpenML families, using the same paired bootstrap gate as C10 and seeds 71 and 283. Run both models with identical configurations and fit partitions for the two arms. Confirm on held rows, allowing exact ties when calibration preserves the control. No refit or changes after viewing held AUC.

**C11 completed**: The alternative changed the default weight once, improving Credit-g by 0.01440 AUC with a paired interval spanning zero. Five trials tied exactly. The promotion gate found zero confirmed families and zero credible regressions.

## 2026-12-10 — C09 measured coverage

The first Kaggle collection stopped at HTTP 429 after retaining 55 code snapshots. The resumed batch increased the total to 108 eligible snapshots from 123 inspected contests, with three seconds between requests. The pinned DrivenData archive added 206 fetched files and Codabench added 1,654 public metadata rows. The merged static index covers 533 parsed sources, 167 contests, 144 attributed placements and 1,701 observations. Two source receipts could not be structurally parsed; 26 individual code units were skipped. Retain the full machine-readable coverage receipt and role-specific count boundaries.

## 2026-12-10 — C12: interactive exploration on ARC-AGI-3

**Hypothesis**: Observation history can separate ambiguous visible states, and a shallow graph of observed transitions can route the policy to unexplored actions. The frozen anonymous plan proposed both mechanisms before review of participant solutions.

**Protocol**: Pin the organizer's simulator and freeze the 25 public game versions without playing them. Use a deterministic hash order for 12 development IDs and 13 confirmation IDs. Compare uniform actions, per-frame novelty, novelty with the last frame and action, and a bounded route to the nearest observed state with unexplored actions. All policies use the same legal click grid and 384-call limit per game and seed, including resets. Use seeds 41 and 83. Clear policy state when the level changes or a lost game restarts. Select by mean development scorecard score and confirm against the novelty control. Break ties in favor of retaining the control and then simpler variants. Report the organizer's offline score and game-paired uncertainty as public development evidence.

**C12 completed**: The novelty control scored 0.03980 on development, with two levels across 24 runs, and remained selected. Confirmation on 13 new public game IDs yielded zero levels across 26 runs. The graph triggered zero route calls in its 24 development runs. All 122 traces and scores replayed exactly. The smoke check identified multiple SDK scorecard records from reset handling; the evaluator uses the official per-environment aggregate. The final Kaggle top-ten cutoff of 53.01 refers to the organizer's private population.

## 2026-12-10 — C13: exploration coverage and object-aware clicks

**Hypotheses**: An individual click grid may cause the policy to exhaust the action budget before testing every action family. Count action types first and positions second, and check whether it enables routes. Separately, keep the same number of click choices but replace up to 48 grid points with representatives of colored connected components observed in the current screen.

**Protocol**: Reuse the pinned C12 game populations, seeds and action budgets. Compare plain novelty, novelty with object-aware clicks, novelty balanced by action type, and balanced novelty with routing. Balanced novelty and balanced routing keep the same action candidates. The object variant keeps the ordinary novelty rule. Select by development score only and compare the selected recipe to novelty on the 13 previously measured public games. Preserve the prior exposure and count actual route calls. A confirmed transfer requires a positive paired interval across game IDs.

**C13 completed**: Object-aware clicks raised development score from 0.03980 to 0.29486 and reached three rather than two levels. Both arms had zero score and zero levels on the 13 public confirmation IDs. Instrumentation reproduced the action traces and established that the balanced graph reached its search trigger 739 times but found no route to a known state with an untested action type. The original graph had zero triggers.

## 2026-12-10 — C14: standardized MLE-bench replay

**Hypothesis**: Group-aware supervised selection and fold-fitted spaceship features can outperform a fixed linear recipe on the standard MLE-bench Spaceship Titanic split. An explicitly separate challenger tests whether predictions improve on passengers whose group is observed with labeled outcomes in the supplied training data.

**Protocol**: Pin the MLE-bench preparation and accuracy grader. Require all published prepared-file checksums. Fit and select using only the prepared public training split, with the same group-aware internal protocol across supervised arms. Freeze the guided and neutral recipes and refit on all public training rows. For the only extra challenger use `(4 * guided_probability + sum(training_group_labels)) / (4 + training_group_size)`; unseen groups preserve the guided prediction. Freeze CSVs before the grader sees them. Report accuracy and group-paired intervals on the MLE-bench holdout with overlapping and disjoint passenger groups shown separately. This data source previously appeared in a different internal benchmark split. The MLE-bench test is sampled from Kaggle training data.

**C14 completed**: Exact benchmark preparation matched all four published file checksums. The guided recipe reached 81.95% against 78.97% for neutral boosting and 77.59% for the linear baseline. The guided-minus-neutral group-paired interval was +0.91 to +5.40 percentage points. Conditioning on training-group labels decreased accuracy to 81.03%, with zero changes on disjoint groups. The independent scoring process and repeated isolated fit verified all four prediction hashes. The main-suite Spooky Author Identification archive remained inaccessible with HTTP 403.

## 2026-12-10 — C09 second collection batch

The 240-contest batch completed with 179 additional public notebook snapshots and no provider stop. A read-only ledger snapshot rebuilt the combined index and SQLite integrity checks passed. The index contains 712 files, 341 distinct provider/contest entries, 49 identified techniques and 2,625 static observations. The live ledger and immutable export were preserved separately. The remaining 2,908 registered contests are queued through the same official API with the three-second interval.

## 2026-12-10 — C15 Kaggriculture

The anonymous case plan proposed forecasting sale prices from earlier quotes and pricing the producer's own effect on later market quotes. Test both in the pinned official interpreter with a shared crop, cash and route policy. Restrict production to the three single-harvest crops. Each arm waters and routes the same way, sells from the shed and compares sale value per day before planting.

Freeze one control using the current quote, one arm using a causal blend of current and earlier daily quotes, and a third applying a marginal-volume correction to the same causal quote. Record the observed next-harvest price error as a mechanism check. Choose by development win equivalents, then compare against the control on new seeds with both seats and a stronger adaptive opponent. Report wins, draws, margins, a seed-paired interval and action latency. The official tournament uses matchmaking and Bradley–Terry ratings.

**C15 completed**: All 432 match traces, daily quotes, outcomes, and terminal balances reproduced. Causal smoothing changed no actions and increased price MAE for all three crops. The volume policy had 89.58% confirmation win-equivalents against 87.50% for the matched control. The seed-paired interval was −4.17 to +8.33 percentage points. All changes in win rate came against the fixed melon opponent. The interval crosses zero.

## 2026-12-10 — Blind mechanism audit and C16

The isolated Eedi and NFL Contact Detection plans and their graphs were committed before reviewing participant solutions. A ranked reference graph was constructed from each top-five team and Eedi rank 8 with code and author reports identified per node. Recurring gaps were listwise ranking and trainable retrieval on Eedi, plus target-pair masks and learned multimodal stacking on NFL.

**C16 registered**: Isolate negative selection on BEIR SciFact and FiQA. Hold the 50 candidates, lexical features, logistic model, seed and counts fixed. Compare the nearest five unjudged or zero-rated candidates with five randomly selected from the same eligible pool. Exclude all known positives. Train on official train qrels and score on disjoint test queries with nDCG@10 and a paired query bootstrap. A positive conclusion requires intervals above zero in both seeds and both collections. This is a supervised reranking test; training a dual encoder would require a separate experiment.

**C16 completed**: Hard-only negatives reduced nDCG@10 by 0.07315 to 0.07752 for SciFact and 0.00937 to 0.00956 for FiQA compared with random negatives from the same pool. The four query-paired intervals exclude zero. Both logistic rerankers severely underperformed simple lexical candidate ordering on FiQA. The repeat matched scores and prediction rankings for all arms. The reference method remains a hypothesis for representation learning. The default experiment guide now requires lexical controls and candidate recall diagnostics for staged retrieval.

## 2026-12-10 — C17 ARC-AGI-2 object-relative synthesis

**Hypothesis**: Explicit object selection and transformation improve upon whole-grid shape and palette search. Diversifying attempt two across operation families improves ambiguity coverage under the same two-attempt scoring.

**Protocol**: Use the existing anonymous case-101 plan and the pinned ARC Prize public release. Freeze a new hash split of the training directory outside the previously used 120-task development sample. Use 160 tasks for development and 160 for once-only confirmation. Report the 120 organizer evaluation tasks with prior aggregate exposure as a separate panel. Compare the original shape-and-color recipe, a single-step object grammar, and the same grammar with diverse second attempts. Search may inspect only known demonstrations and test inputs. Score submissions independently from inference, using exact pass@2 over individual outputs. Register and freeze the development selection before opening confirmation scores. Rules may generalize across current-task demonstrations but have no test-label or task-ID-specific logic.

**C17 completed**: Objects won 7/170 development outputs against 5/170 for the array control and met the frozen two-hit gate. Alternate ordering of the second attempt yielded the same development predictions. Both fitting arms tied at 5/167 on the separate public-training confirmation and 0/167 on the reused organizer-public evaluation. No candidate in the full pool recovered a correct answer on the organizer-public panel. The isolated repeat denied network and reference access and reproduced seven prediction digests. The object extension is retained as a research baseline without promotion.

## 2026-12-10 — C18 external symbolic ARC reference

AlexNot adds parse selection, learned-on-demonstrations program synthesis with a compression objective, and posterior-based aggregation. Register the authors' unchanged default CPU implementation as an external baseline. Exclude both its shipped task labels and the organizer labels from its execution sandbox and pass only C17's same scrubbed organizer-public inputs to it. Freeze predictions before applying the same evaluator. Keep the two solvers' compute budgets, provenance and prior public exposure visible.

## 2026-12-10 — C19 compute allocation transfer

**Hypothesis**: Redirecting a fixed selection budget toward promising candidates can increase independently scored quality. ARC leaders allocate inference dynamically. This experiment evaluates a related selection mechanism for boosted trees. Hyperband motivates the budget accounting and fixed stage schedule.

**Protocol**: Pin three previously untested OpenML families. Use the same eight LightGBM candidates, preprocessing and partition for uniform allocation and successive halving. Uniform allocation screens all eight at 96 iterations. Racing allocates 48 to eight, 48 more to four, and 96 more to two. Each arm selects on the same development rows, then performs one fresh 192-iteration fit without looking at held labels. Both arms have a 768-iteration nominal screen budget and the same final fit allowance. Run two repeats per family. Electricity uses whole-day temporal splits and day-paired uncertainty. Track achieved iterations for every candidate, runtime and held metrics. No policy adaptation after scoring.

**C18 completed**. AlexNot hit 21 of 167 outputs and the matched C17 baseline hit zero. The same 120 organizer-public tasks were graded with the same exact two-attempt metric, with a paired gain interval of +6.82 to +19.66 points. The pinned reference consumed about 859 seconds of elapsed time across four workers. Four task processes reached the outer timeout. The result supports using the stronger reference for subsequent ablations and leaves budget-matched mechanism effects unresolved.

## 2026-12-10 — Sealed train and grade integration

The Electricity contract passed the full workflow with held labels and the source CSV inaccessible to the fit process. The linked local code index provided 15 observations across four reported hypotheses. The selected linear recipe refit on 33,840 permitted rows. The independent grader returned 0.83731 AUC on 11,376 later rows. A separate regression test removes the private panel during fitting, proves the frozen recipe can be resumed without rerunning the search, checks byte-identical exported predictions on resume, and checks that altered held labels are rejected.

**C19 completed**. All six held prediction files reproduced exactly. The two screening policies spent the same 768 rounds and refit with 192 rounds. Racing improved one Electricity window by 0.00862 AUC with a positive interval and lost 0.00250 AUC in the second MagicTelescope repeat with a negative interval. No family passed both confirmation repeats. Retain the uniform policy for this grid. LightGBM required position-preserving feature aliases for the telescope source's colons. The technical correction was made before scoring and verified by replay.

## 2026-12-10 — C20 resources and routing in Kaggriculture

**Hypothesis**: Coordinating multiple daily workers over distinct crop jobs increases harvested volume and terminal bank balances. This tests a missing resource-allocation mechanism in the frozen blind plan and the prior no-hire policy. The matched no-hire routing arm separates the new scheduling rule from the effect of worker capacity.

**Protocol**: Reuse the pinned Kaggriculture interpreter and prior rolling-volume controller. Keep crop scoring and cash reserve fixed across candidate crew variants. Compare zero, one and two hired workers at the same nine-plant cap. Compare fifteen against nine plants with two workers. Freeze development seeds, confirmation seeds, mirrored seats and separate scripted opponent suites before opening scores. Choose by development win equivalents and bank margin, then report paired confirmation intervals and per-opponent scores. The measured result applies to this local league.

**C20 completed**. The preselected two-worker 15-plant recipe won 72 of 96 held matches. The prior control won 26 and drew 20. Both two-worker variants lost to the flexible three-worker script across all 24 matched seeds and seats. At that opponent, the 15-plant arm had a worse bank margin than the 9-plant arm. The no-hire routing ablation also lost to the prior control. All 660 functional traces reproduced; a separate check recomputed outcomes from terminal banks. [C20 report](../benchmarks/campaign/reports/kaggriculture-c20-20261210.json)

### Idea catalog audit and C21

- Snapshotted 1,178 source files across 793 competitions with 4,481 code observations. Verified the rebuilt SQLite integrity.
- Audited organizer-published M5 Accuracy source for ranks 1, 2, 4 and 5, plus author reports for ranks 3 and 7. Pinned evidence for six dependency graphs. Added 15 experiment cards mapped to M5, Eedi, NFL and ARC nodes.
- On 16 authored profiles, adding declared data prerequisites improved mean nDCG@3 from 0.747 to 0.945 where a relevant idea existed. Incompatible suggestions in the top three went from 12 to 0. These are lookup results.
- C21 compared the same weekly HistGradientBoosting forecaster on 13 UCI Bike Sharing origins. Calendar features changed MAE from 61.28 to 60.93. The paired origin interval of −2.23 to +1.31 did not meet the registered confirmation threshold. The 47 holiday hours warrant a larger follow-up.
- [Lookup and reproduction](../benchmarks/campaign/IDEA-LOOKUP.md), [M5 audit](../benchmarks/campaign/M5-NOTEBOOK-AUDIT.md), [coverage receipt](../benchmarks/campaign/coverage-idea-catalog-20261210.json).


The public notebook collector resumed from its existing ledger after a transient connection failure. The rebuilt code index verified 1,220 files across 826 competitions and 4,654 static observations, including nine code files audited for M5. One 14.4 MB M5 notebook remains covered by the manually-reviewed graph and is above the static index file cap. [Coverage receipt](../benchmarks/campaign/coverage-post-c20-20261210.json)

## C22 sealed fit budget and export verification

Replaced the additional inner holdout in the default sealed path with the prepared development folds. The registered path persists model-fit attempts, counts interrupted attempts and resumes from validated checkpoints. The selected recipe and matched baseline are refitted and exported before the grader reads held labels. An export check runs separately with the private targets, source files and network denied.

Electricity, Spaceship Titanic and SMS Spam used the same held rows across versions. The fit counts changed from 9/19/13 to 9/9/9. Electricity AUC improved by 0.01528. Spaceship accuracy declined by 0.00228 and SMS average precision remained equal. The three experiments assess the workflow on three different local task structures. [C22 results](../benchmarks/system/RESULTS.md#c22--budgeted-sealed-execution)

## C23 evidence-based candidate allocation

Added a guarded evidence slot to the sealed workflow. A ranked and applicable card may offer one locally implemented recipe, holding the first guided control and the slot count fixed. Sources from the destination contest are excluded. Explicitly registered categorical values are now preserved during CSV ingestion, including numeric codes.

Across six tasks and two seeds, C23 changed ten of twelve shortlists under the same fit-attempt limit. Four forecast comparisons had negative paired intervals. The text and typed access-control results did not meet the promotion rule. The low-cardinality Spaceship control reproduced guided predictions. The three bindings retain scoped negative or inconclusive evidence. [C23 report](../benchmarks/system/RESULTS.md#c23--one-executable-idea-at-a-fixed-screening-budget)

The next completed notebook collection batch increased the verified index snapshot to 1,254 files in 860 competitions, with 4,808 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c23-20261210.json)

## C24 Gemma paper-track trace audit

The authenticated Kaggle CLI listed files but denied direct requested files in four remaining cases. The paper and robotics listings exposed a placeholder. Used the published author traces for an independent paper-track calibration audit with 1,350 episodes, 150 tasks and 11 repositories.

Verified the strict verdict definition, paired effects and a repository-held configuration policy. Lowering the thinking cap from 4,096 to 1,024 produced 48 passes in both arms, with nine gains and nine losses. The three-arm repository-held policy also tied fixed D69 and exchanged ten gains for ten losses. Neither policy was promoted after the two-arm, temperature-matched seed replication. The clock-notice comparison was sensitive to the reference seed and temperature. Repeated the audit byte for byte and associated this scope with the frozen paper-track case. [Report](../benchmarks/campaign/reports/gemma-trace-audit-c24-20261210.json) · [Access audit](../benchmarks/campaign/reports/cohort-access-refresh-20261210.json)

The next verified index snapshot contains 1,295 files across 901 competitions and 4,949 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c24-20261210.json)

## C25 and C26 occupancy perception and camera transfer

C25 executed the perception part of the frozen robotics plan. Normalization plus connected-region shape raised held and stress macro-F1 from 0.64424 and 0.61228 to 0.93506 and 0.93295. Abstentions counted against recall on labeled clips. Persistence alone and shape without normalization did not improve either panel.

C26 kept the weights, thresholds and clip aggregation on 242 CDnet motion clips. Both arms initialized camera backgrounds from the same 128-frame unlabeled prefix. The combined method scored 0.93141 versus a 0.92773 raw control. The shape branch reduced false clears from four to zero and increased false occupancy from 13 to 16. One camera improved, one tied, and one got worse. The consistent transfer gate failed. Both experiments repeated with byte-identical predictions and grades. The idea catalog keeps this method as a scoped experiment suggestion. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c25-and-c26--from-rendered-occupancy-to-real-video-motion)

The verified index now contains 1,353 files across 959 competitions, 5,094 static observations and 151 ranked entries. [Coverage receipt](../benchmarks/campaign/coverage-c26-20261210.json)

## C27 Resumable command and offline demonstration

Added a single contract-to-report command for the registered workflow. It binds the source, contract, evidence and isolation mode. Fit, export verification and grading run in dedicated processes. The macOS run checks source, held target and network restrictions before fitting. The report declares when only process separation was applied.

The C22 Electricity, Spaceship and SMS replays preserved the scores, paired intervals and prediction hashes with nine fits each. Re-running consumed zero fits. A clean Python 3.12 install generated the demo data and reproduced held RMSE 53.20424 with eight fits. The demo retained its linear control. [Protocol, cost and results](../benchmarks/system/RESULTS.md#c27--one-command-from-contract-to-independently-graded-report)

## C28 Matched calendar representation ablation

The two forecast regressions in C23 included a change from boosting to Ridge. The controlled replay matched those predictions and isolated feature effects. Cyclic calendar features improved Ridge on the two original panels. Both paired intervals crossed zero for their effect on boosting. A categorical hour-by-working-day interaction improved the same Ridge control on Capital Bikeshare, I-94 and Seoul. It remained worse than boosting on I-94. The catalog records a cheap candidate and preserves the tree comparison. Fifteen fits yielded identical digests on a repeat, with source, targets and network denied. [Protocol and results](../benchmarks/system/RESULTS.md#c28--isolate-calendar-representation-from-learner-choice)

The verified code index now covers 1,005 competitions with 1,399 files and 5,183 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c28-20261210.json)

## C29 Protected evidence challenger

Added an opt-in policy that preserves the guided shortlist prefix and binds the final candidate to a compatible same-learner control in that prefix. The forecast, text and high-cardinality data profiles propose separate changes. The controlled comparison used nine datasets and two seeds with 126 development fits in each policy.

The two original forecast panels reproduced their guided predictions. The new shortlist changed 16 times and reproduced 11 final prediction sets across all 18 comparisons. Four estimates declined and three improved. Every paired interval included zero, so the promotion gate stayed closed. Seoul showed a separate failure mode. Its cheap hourly profile improved the first-fold score but changed which components could enter the final blend. [C29 results](../benchmarks/system/RESULTS.md#c29--keep-the-guided-challengers-when-screening-a-matched-idea)

The repeat reproduced all 72 prediction hashes. The 21 binary differences in text model files were traced to the process-local stop-word cache. The verified source index now covers 1,071 competitions and 1,465 source files. [Replay receipt](../benchmarks/system/paired-evidence-c29-results.json) · [Coverage receipt](../benchmarks/campaign/coverage-c29-20261210.json)

## C30 External expression-window test for the frozen Tour case

Used the CC0 Roadmap E047 mirror after the competition's original labeled file returned 403. The verified join produced 18,437 labeled autosomal windows. Five chromosome-held folds separated fitting, export verification and independent grading. The median expression cutoff was recomputed from training chromosomes in each fold. Both repetitions produced the same prediction hashes and model hashes.

Fixed shallow boosting improved mean chromosome AUC from 0.90602 to 0.91390 with raw inputs. Appending three symmetric summaries per mark raised boosting to 0.91594 and changed logistic AUC by −0.000002. The added summaries improved 14 chromosomes and reduced AUC on eight. This gives the Tour case an external measured proxy with its original access limitation intact. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c30--expression-windows-on-held-chromosomes)


## C31 External KneeMRI and ranked RSNA solution graphs

Ran 24 matched CPU fits per replay on the Manjaro server. The external test covered 909 exams and a single ACL outcome. No registered contrast passed for both seeds. Pooled AUC was 0.51169 to 0.56025. Two thirds of the positive-negative pairs were cross-fold, and decomposing the pairs explained a reversal in the seed-41 attention comparison. A third replay fixed a truncated sealed-plan hash in the metadata and confirmed exact model exports, forecasts and metrics. The frozen cohort now has nine measured cases and zero official SuperML rankings.

Compared source graphs for ranks 1, 3, 5 and 10. Added four context-gated ideas for weak supervision, partial targets, restricted pooling and inference fallback. The code review and the controlled external measurement have separate evidence. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c31--slice-aggregation-on-external-kneemri-examinations)


## C32 File localization on independently graded repository snapshots

Evaluated the frozen Gemma plan's localization stage on 50 tasks from seven SWE-bench Verified repositories. BM25 recall was 61.00%, latent-semantic fusion reached 68.33%, and replacing context with import neighbors fell to 57.33%. The test used one fixed LSA seed and repository-paired intervals. Neither technique met the promotion rule. The two isolated runs reproduced the prediction and grading receipts. [C32 result](../benchmarks/campaign/RESULTS.md#c32--locate-python-edits-from-a-frozen-repository-snapshot)


## C33 Linux isolation for the single contract workflow

The new explicit Linux backend reproduced exports and resumed Electricity, Spaceship, SMS and Diabetes with zero added fits. Cross-host inspection found one source of portability differences. The capped character vocabulary selected different terms from a shared frequency tie on SMS, even though datasets and recipe IDs matched. Record backend and package versions and validate stability of the selection rule before claiming equivalent refits. [C33 results](../benchmarks/system/RESULTS.md#c33--run-the-complete-workflow-under-linux-isolation)


## C34 Stable ordering at the character feature cap

Verified the same ordered stable vocabulary on Mac and Linux for three fixed text panels. Cross-host maximum probability differences for SMS and Disaster Tweets fell from about 0.026 to at most 1.9 × 10⁻¹². The uncapped panel retained its score. Both capped panels had slightly lower estimates with paired intervals spanning zero. Added an opt-in paired recipe and evidence card. [C34 comparison](../benchmarks/system/RESULTS.md#c34--break-character-vocabulary-ties-deterministically)

The next collection batch checked 120 registered Kaggle contests. The verified index now contains 1,589 files across 1,194 competitions, with 26 independently sourced solution graphs in the detailed audit. [Coverage receipt](../benchmarks/campaign/coverage-c34-20261210.json)


## C35 Shared contract workflow for retrieval

Added a retrieval adapter to the same entry point as tabular, text and forecasting. On SciFact, development selected random-negative reranking and held nDCG@10 rose by 0.04184. On FiQA, development kept the lexical control. The held candidate pool lacked a relevant document for 258 queries. Linux isolation and exact export replay passed, and both completed runs resumed with zero fits. [C35 evaluation](../benchmarks/system/RESULTS.md#c35--one-contract-for-document-retrieval)


## C36 Fixed-depth retrieval candidate pool

Measured TF-IDF, BM25, BGE-small and reciprocal-rank fusion on SciFact, FiQA and ArguAna at 50 candidates per query. The fused list raised FiQA recall from 40.28% to 60.82%. It had lower first-page nDCG than BGE alone on FiQA and ArguAna in the post-hoc comparison. Both dense options passed the registered candidate-stage gate for a workflow comparison. The first grader rejected five unreachable positives in ArguAna. The documented correction preserved the released judgments and predictions. Two isolated ranking runs reproduced the candidate bytes and independent grades. [C36 results](../benchmarks/system/RESULTS.md#c36--compare-candidate-quality-at-the-same-retrieval-depth)

## C37 Match reranking budgets across fixed candidate sources

The shared workflow now accepts an ordered candidate snapshot with validated IDs and a pinned digest. Reran the TF-IDF control, BGE and BM25+BGE fusion on SciFact and FiQA. The fused pipeline advanced to an independent evaluation under the registered gate. Development kept the unmodified BGE and fusion orders in all four cases. Binding extra held-label aliases in the sandbox and resuming produced six unchanged workflow receipts. [C37 results](../benchmarks/system/RESULTS.md#c37--compare-complete-retrieval-workflows-at-fixed-depth)

Rebuilt the verified source index at 1,806 files and 1,408 competitions. The registered Kaggle pass visited 3,271 listings and captured 1,357 eligible notebook or script snapshots. Four new Optiver graphs cover two competitions and three new catalog cards specify transfer experiments. The author report and repository anchors distinguish safe sources of observable context from assumptions about future rows, peer arrivals or delayed labels. [Coverage](../benchmarks/campaign/coverage-c37-20261210.json) · [Optiver audit](../benchmarks/campaign/OPTIVER-SOLUTION-GRAPHS.md)

## C38 Bind primary studies to task profiles and measure one MLE-bench transfer

The catalog now links 19 reviewed papers to 42 ideas. Sealed workflows record a capability-filtered paper shortlist. Crossref discovery generates metadata leads for uncovered topics. The catalog hashes the resolved analyses alongside the ranked solution evidence. [Paper lookup](../benchmarks/campaign/IDEA-LOOKUP.md#find-and-audit-scientific-papers)

Inventory confirmed the exact MLE-bench v1 split of 75 tasks. The Spooky Author Identification preparation reproduced all four upstream checksums. Three isolated seed runs picked among binary logits, TF-IDF and a supervised NB log-ratio adaptation. The official grader scored 0.44091, 0.40848 and 0.40848 log loss. The bronze cutoff is 0.29381. The replay matched all three frozen submissions and development choices exactly. [Benchmark protocol and results](../benchmarks/campaign/MLE-BENCH.md)

## C39 Separate probability quality and execution in the market track

On six held days each for BTCUSDT and DOGEUSDT, trade-flow features improved BTC RMSE from 5.04297 to 5.03869 bps and worsened DOGE RMSE from 7.67210 to 7.67706 bps. All four spot arms lost after the headline simulated costs. The quote midpoint was a strong baseline on 35 held Kalshi markets. Recalibration changed log loss from 0.59292 to 0.58517, while adding quote context raised it to 0.59392. Both binary probability exports repeated exactly. [Predefined contracts and results](../benchmarks/system/MARKET-REPLAY.md)

Four market papers and three hypotheses entered the scientific evidence index. A second official MLE-bench task reproduced the upstream Leaf Classification checksums. The linear control won all three development selections and achieved 0.06297 held log loss versus a 0.01526 bronze cutoff. All repeated submissions matched their original hashes. [Leaf evaluation](../benchmarks/campaign/MLE-BENCH.md#leaf-classification-descriptor-transfer)

## C40 Recover the Airline S6E10 train population

A pinned public mirror matches the official CSV names and byte lengths. The planned ordinal-representation experiment now uses the competition train mirror. On 174,909 held rows the ordered and categorical arms achieved 0.957267 and 0.957344 AUC. The development rule retained the ordered arm. Eight recorded fits and one full-data export were independently repeated with exact model and prediction hashes. The 299,844 test predictions remain ungraded by the host. A reproduced checkpoint error led to a regression test for JSON fit artifacts in the shared budget ledger. [C40 experiment](../benchmarks/campaign/RESULTS.md#c40-airline-satisfaction-on-the-recovered-competition-training-mirror)

Checked all ten final reference placements and indexed six code-anchored decisions from the winner. The graph comparison yielded two testable developments beyond the frozen plan, class-conditional likelihood modeling and fit-excluded aligned logit stacking. [Solution graph](../benchmarks/campaign/AIRLINE-SOLUTION-GRAPH.md)

## C41 Compare conditional tabular likelihood with a second booster

Implemented binned naive Bayes and tree-augmented naive Bayes as CPU alternatives to the class-conditional scoring branch in the Airline winner graph. Matched each booster-plus-likelihood blend with a two-booster control on eight panels across four families. The conditional blend lost 0.00656 and 0.00594 AUC on Airline. Zero confirmation families passed the two-repeat gate, and three confirmation panels had credible declines. Group resampling preserved the conclusions for sources with repeated feature rows. Repeated isolated fits reproduced all 32 model files and eight prediction files. The catalog now links the observed negative transfer, pinned competition code and two primary research sources. [C41 protocol and results](../benchmarks/campaign/RESULTS.md#c41--test-class-conditional-likelihood-as-an-alternative-ensemble-member)

## C42 Verify a binary OOF stacking policy in the sealed workflow

Added an opt-in logit stack with class and row alignment checks, fit-excluded fold receipts, matched probability and logit means, and a hard fit-attempt budget. Three identical refitted members serve all configurations. The main eight-panel comparison found one passing confirmation family, Phoneme. The held Electricity effect reversed across origins and one comparison regressed credibly. A separate diagnostic found that the best OOF-selected Extra Trees member beat the stack on both Phoneme held panels. The stack stays opt-in. The chronological workflow also resumed with zero new fits and an unchanged evaluation receipt. [C42 evidence](../benchmarks/campaign/RESULTS.md#c42--evaluate-oof-logit-stacking-against-two-fixed-means)

## C52 Recover source code dependencies at competition scale

Scanned 3,582 pinned source records and built partial graphs for 476 records in 414 contests. Of these, 233 files in 214 contests show a dependency between distinct methods. Independently mapped 3,506 edge endpoints to exact AST calls and verified the source digests. Both databases replayed byte-for-byte. The bundled search withholds held-contest code by scope, URL and digest.

Reviewed the ranked American Express, IceCube and PlantTraits pipelines against original team reports and pinned code. The resulting index has 79 reviewed solution graphs in 22 evaluation scopes. Linked notebooks and repositories retain the identity of the citing team separately from the source attribution. Kaggle capped additional notebook requests with HTTP 429. GitHub capture remained available. [Measurements and locators](../benchmarks/campaign/reports/code-flow-c52.json)

## C53 Increase graph coverage and link materialized outputs between scripts

Captured source code from 332 additional contest and repository pairs. On the resulting 5,992 pinned source records, following explicit PyTorch fields and functional calls increased partial graph coverage from 606 to 721 records. The index gained 26 candidate file I/O handoffs. The SQL builds reproduced byte-for-byte, and 6,900 source locations matched exact parsed calls. A local author-text rule experiment had sparse coverage and incorrect attribution in its initial pass.

Reviewed six original ranked solutions across five competitions. Two Google Universal Image Embedding pipelines shared a smaller backbone learning rate and differed in final fine-tuning. The new review queue links 104 remaining entries to cited code graphs with dependencies between distinct methods. [Coverage, run receipts and source anchors](../benchmarks/campaign/reports/code-flow-c53.json)

## C54 Trace Keras branches and training declarations

On the same 5,992 pinned source records, extending the analyzer to Keras increased partial graph coverage from 721 to 944. Traceable constructs now include functional branches, application inputs and outputs, sequential layer declarations, and optimizer, loss and callback bindings to fit. A database regression covers distinct losses declared at one source call. The expanded corpus contains 1,016 partial graphs across 654 contests and 997 distinct source digests. Independent checks matched 16,080 edge endpoints to exact AST calls. The code, handoff and joined indexes replayed byte-for-byte.

Reviewed seven previously pending ranked solutions and added a fit-only categorical embedding hypothesis tied to the Rossmann team's chronological and shuffled paper comparisons. The paper's metric and populations are recorded independently from the contest. [Source provenance, audits and result counts](../benchmarks/campaign/reports/code-flow-c54.json)

## C55 Expand source depth and review a complete runtime-ranking top ten

The matched-source run increased graphs from 1,016 to 1,244 across the same 6,469 pinned files. The new dependencies cover tabular inputs, declared cross-validation and scoring of tracked predictions. A deeper capture of pinned repositories supplied 1,634 more source files. Expanded coverage was 1,473 source graphs across 751 competitions, including 1,437 distinct file digests. The build rechecked 21,180 source coordinates and replayed all three indexes byte-for-byte. The targeted notebook batch stopped on HTTP 403. [Coverage and source receipts](../benchmarks/campaign/reports/code-flow-c55.json)

Reviewed places 1 through 10 in Google Fast or Slow and registered a matched comparison of ranking objectives. The evidence catalogue now contains 102 ranked solution graphs across 34 scopes. The local review backlog has 3,760 pending entries, including 254 with an exact citation to a source graph containing dependencies between distinct methods. [Ten diagrams and paper comparison](../benchmarks/campaign/RUNTIME-RANKED-GRAPHS.md)

## C56 Trace image preparation and expand three ranked cohorts

Torchvision and Albumentations declarations now distinguish ordered components from stochastic choices. Tracked sequential model fields and vision transforms connect to their calls. On the fixed C55 panel, this increased coverage from 1,473 to 1,673 graphs. Expanding pinned repository depth and retrying captures added 3,311 file receipts. The resulting index has 2,166 partial source graphs over 790 contests, including 2,067 distinct file digests. All three builds replayed byte-for-byte, and 42,372 edge locations were checked against parsed source. Two scopes remained capped by their file-byte budget. [Counts and capture recoveries](../benchmarks/campaign/reports/code-flow-c56.json)

Reviewed 19 ranked solutions across Sleep States, Feedback Prize and Categorical Encoding. The index now has 121 ranked graphs in 37 scopes. The comparison cards register fixed-proposal event decoding and matched contiguous masking. Both still require measured transfer. The local review queue contains 3,741 pending positions, including 354 linked to source graphs with cross-method dependencies. [Solution diagrams and paper analysis](../benchmarks/campaign/EVENT-TEXT-TABULAR-RANKED-GRAPHS.md)

## C57 Package the research index and verify it through sealed workflows

The published snapshot went from 56,573,952 SQLite bytes to 6,112,592 gzip bytes. Repeated packing reproduced the gzip digest and unpacking reproduced the SQLite bytes. Seven query outputs matched the uncompressed index. The median for a local coverage command was 0.149 seconds on SQLite and 0.249 seconds with local decompression. Workflows froze raw SQLite bytes before fit, so run receipts refer to the same database digest across encodings. [Bundle sizes, hashes and query checks](../benchmarks/campaign/reports/index-bundle-c57.json)

On independent local chronological bike and grouped sentiment holdouts, the uninterrupted raw-index arm and the interrupted gzip-index arm matched their saved predictions, research references, model selection and grader identities. The macOS sandbox probes verified restrictions for held files and network access. The text estimator files had process-dependent joblib hashes. A diagnostic on in-memory copies isolated the fitted vectorizer's stop-word cache identifier. The stored exports in each run passed exact prediction replay. [Two-family workflow receipts](../benchmarks/campaign/reports/index-bundle-c57.json)

## C58 Evaluate ranking transfer and document the OTTO top ten

The two local panels compare pointwise MSE with pairwise hinge and ListMLE at two training widths and three seeds. Both ranking objectives clear the simultaneous paired intervals against the matched control at both widths. The pairwise gain at width 24 is +0.05447 nDCG@10 on SciFact and +0.04285 on chronological Seoul Bike. Three fits reproduce all 36 parameter, prediction and sampler hashes. An initial report serialization error was corrected and the two complete evaluations match. The finding is tied to the measured panels and reranking quality. [Protocol, results and reproduction](../benchmarks/campaign/RUNTIME-RANKED-GRAPHS.md#c58-measured-transfer-to-text-retrieval-and-time-of-day-ranking)

Ten new OTTO graphs cover all final top-ten placements, with 47 dependencies and three pinned code anchors from the third-place member branch. The matched-budget candidate allocation idea is registered. Author measurements and our local comparisons are indexed independently. [OTTO graphs and comparison hypotheses](../benchmarks/campaign/OTTO-RANKED-GRAPHS.md)

## C59 Bundle provenance at contest scale and review the ECG Digitization top ten

The local author catalogue now contributes portable review data for 2,480 final team places across 538 competitions. The snapshot links 2,478 original posts to document coordinates, including 1,857 with connected document structure and 426 with an exact code graph citation. Two missing openers are represented explicitly. The existing restricted-contest filter excludes 17 links. Original writeup text is read locally to verify digests and stays outside the bundle. The embedded and external-catalogue queues match. Rebuilding and packing the index reproduced the bytes, and replay checked all 16,743 coordinates. [Source and query audit](../benchmarks/campaign/reports/portable-writeup-review-c59.json)

Examined all ten final ECG Digitization positions. The index adds 52 pipeline nodes, 46 dependencies, three pinned code anchors and 24 method guides. The crossing-supervision paper adds a matched research hypothesis with both gains and region-specific deterioration. A second hypothesis isolates one-pass raster resampling under identical geometric maps. The combined backlog has 3,721 pending places, including 347 with code edges between distinct methods. [Ten diagrams and methods](../benchmarks/campaign/ECG-RANKED-GRAPHS.md) · [Coverage](../benchmarks/campaign/research-index-coverage-20261210.json)

## C60 Separate resource coverage from dispatch optimization

The Kaggriculture simulator confirmed 70/96 wins with five crops versus 48/96 with three under both dispatch rules. Joint assignment improved bank margins but changed no outcomes. The selected policy still lost all 24 games against the strongest held opponent. Independent replay reproduced the 192 development and 384 confirmation games. These results apply to the scripted league. The official rank remains unknown. [Protocol and traces](../benchmarks/campaign/KAGGRICULTURE-RANKED-GRAPHS.md)

Five ranked graphs add 18 dependencies. Replay label correction and function-preserving growth remain open hypotheses. Rebuilding the portable database twice reproduced its raw and packed hashes. Both the portable and extended review queues agreed with the independent primary catalogue. [Index coverage](../benchmarks/campaign/research-index-coverage-20261210.json)

## C61 Compare the original planner, current planner and retrieval

The frozen local Qwen3 1.7B chooser made 48 rotated choices before training. Across 24 sealed runs, 190 fits took 56.1 summed fit-process seconds. Both revised arms reached 99.65% mean vehicle accuracy versus 92.59% with the original instructions. Comment AP gains were small with intervals spanning zero. The index produced identical comment forecasts to the current instructions and raised hourly RMSE by 0.884 on one reused time split. Only one new family cleared both seeds. The rule required two. Retain the default. This measures a constrained decision with fixed implementations. Full agent performance remains open. [Planning protocol and results](../benchmarks/system/SKILL-CHOICE.md)

## C62 Test a retrieved text method outside the original menu

The NB log-ratio card retrieved for comments prompted 18 fits with exact export replay in 17.79 summed recipe seconds. The comment target digests match C61. Against binary features the two sentiment gains were +0.02400 and +0.01185 F1, while spam effects changed sign. Only the first sentiment comparison against binary cleared its paired interval. Keep the candidate experimental. Regrading C61 and C62 from the saved predictions reproduced all 36 paired contrasts. [Text outcomes](../benchmarks/system/text-weight-c62-results.json) · [Index follow-up](../benchmarks/campaign/RESEARCH-INDEX.md#add-measured-outcomes-to-a-separate-index)

The [cohort audit](../benchmarks/campaign/reports/cohort-evidence-c62.json) checks the ten blind brief and plan bindings and their measurement scopes. It records no verified official rankings.

## C63 Check sensitivity to balanced menu orders

The [144 additional choice records](../benchmarks/system/choice-order-c63-votes.jsonl) cover three additional balanced orders, 928,518 input tokens and 77.49 local inference seconds. Two of nine decisions kept the same winner across all four arrangements. The original instructions chose trees on vehicles in all three new arrangements. [Per-arm choices](../benchmarks/system/choice-order-c63-results.json)

## C64 Measure the effect of those choices

All 32 matched arms completed within 252 of 256 fits and 79.06 summed fit-process seconds. C61 prediction hashes matched for each overlapping recipe. The vehicle gain became a tie, comment gains reversed and the energy interaction remained weaker than cyclic Ridge. No task had strict indexed wins over the original across all four designs. This reuses the C61 labels and changes no defaults. [Sensitivity table and receipts](../benchmarks/system/SKILL-CHOICE.md#c63-and-c64-does-the-ordering-matter)

## C65 Transfer balanced proposals to three new datasets

The four policies used 274 fits in 24 isolated runs. The 144 proposal scores took 35.35 seconds in addition to 135.87 summed fit-process seconds. Balanced proposals improved question accuracy over a single cycle, tied the profile router there and on CO, and lost to the router on one ring-count panel. No family cleared the registered primary rule. The current defaults stand. Development replay reproduced all 24 selections. Two text variants produced virtually identical probabilities and the calendar tree lost on later observations despite winning all three folds. [Results and reproduction](../benchmarks/system/BALLOT.md)

The separate seed-42 smoke test ran local inference through export and grading in one command, using 12 fits. A second invocation reproduced the original summary. Its result is excluded from the C65 comparison. [Example run](../benchmarks/system/ballot-example-result.json)

## C66 Compare first-fold diversity on four datasets

All 18 runs and 240 fits completed. The filter changed the board shortlist on both seeds. The nine pairs of held forecasts matched exactly. Keep the experimental flag off by default. [Split definitions, forecasts and cost](../benchmarks/system/DISTINCT.md)

## C67 Measure equal pairs against the actual selected ensemble

Reused the registered C66 development forecasts and refit two changed pairs with four additional fits. Seven ties, two additional correct SST-2 answers on one seed, and a 2.453 RMSE deterioration on the 2014 PM2.5 window. Removing the earliest validation fold reversed the latter development gain. The read-only audit now reports that sensitivity. The panels had prior exposure. [Choices and paired intervals](../benchmarks/system/subsets-c67-results.json)

## C68 Transfer the fold-sensitivity test

The [registered comparison](../benchmarks/system/STABILITY.md) completed 144 shared fits and 36 exports on twelve panels from six new datasets. Replaying all panels reproduced the frozen reports. Per-group losses independently reproduced the grades and paired intervals. The stability veto prevented a regression on Jena 2016, rejected gains on banknotes and Jena 2015, and missed a regression on household power. Keep it diagnostic.

## C69 Verify the ten-case scorecard

The [scorecard](../benchmarks/campaign/SCORECARD.md) was rebuilt from the deadline cohort and the sealed plan and measurement receipts. Two local test files passed SHA256, schema, ordered ID and probability checks over 299,984 fraud and 299,844 airline rows. The access flags refer to the December 10 snapshot. All ten official ranks remain unverified.

## C70 Validate at the forecast horizon

All [16 daily panels](../benchmarks/system/ORIGINS.md) completed 480 fits. All model and CSV replays matched. Repeating the run produced the same report hash. Seasonal validation improved birth forecasts and worsened bridge forecasts. Matching input distributions always chose the same seasonal schedule. Neither primary comparison met the promotion rule.

## C71 Fit a seasonal forecast weight

The [exploratory annual correction](../benchmarks/system/anchor-c71-results.json) reused the C70 predictions after inspection. Recent weights improved three series and worsened temperature. Combined-window weights improved only electricity and bridge traffic. The annual control alone still won on electricity. Replaying the experiment reproduced all 16 frozen choices and losses. Keep the correction opt-in pending new sources.

## C72 Test annual weighting on new sources

The [transfer protocol](../benchmarks/system/anchor-c72.json) ran unchanged on 16 further origins with 480 shared fits. All choices were frozen before grading. The recent weight lowered pooled RMSE on river discharge, tied on sunspots, and raised error on Wikipedia views and Bitcoin transaction counts. Three of eight changed forecasts improved. No source passed the positive lower bound requirement and one had a negative upper bound. [Receipts and losses](../benchmarks/system/transfer-c72/results.json) support keeping the optional export disabled by default.

## C73 Select and refit mixed numeric and text models

[Random Acts of Pizza](../benchmarks/campaign/PIZZA.md) used 60 fits across three seeds. All three group partitions selected the word representation and produced identical submission bytes. The paired AUC difference against metadata was +.03497 with interval [.00618, .06030]. The independent rank-sum check reproduced all six outputs for each seed. The official MLE-bench grader assigned Bronze. The original Kaggle contest awarded no medals.

## C74 Reconcile the MLE-bench pilots

The [coverage audit](../benchmarks/campaign/reports/mle-progress-c74.json) matched six task graders, six board snapshots and 18 threshold evaluations to the pinned checkout. Three tasks passed medal thresholds at all seeds. The remaining 69 unmeasured tasks stay in the inventory.

## C75 Expose measured effects during research

The [context lookup](../benchmarks/campaign/RESEARCH-INDEX.md#search-while-planning-a-task) joins seven comparison records to method queries. It preserves matched controls, study scope, missing capabilities and source hashes. The observed effects inform future experiments. No improvement from using the lookup itself has been established.

## C76 — 2026-12-12 15:53 MSK — From a predictable midpoint to a delayed crossing

**PLANNED.** The C39 spot proxy used prints. A received quote permits a stronger test. On BTCUSDT and ETHUSDT Binance futures use the first UTC day of each month Jan 2024–Apr 2025, separately per asset. One decision every 12 s after 60 s warmup. Train Jan–Apr, expand by one whole day for each May–Aug development day, lock before the final eight dates. No adaptation on held data. The Jan 2025 BTC file was checked for schema and clock quality before registration. No held forecast or PnL inspected.

- On the same features and days, compare zero, return history ridge, + queue imbalance, + normalized best-quote event flow, and a shallow histogram regressor. Test if adding queue and then flow reduces future midpoint RMSE. 2 s primary, 10 s secondary. Compare by date, never count ticks as independent replications.
- For the same tree learner contrast a current-to-future mid forecast with predicting the change between entry and exit midpoints after a 50 ms delay on both legs. Expect less overtrading. Keep a fixed entry rule using the observed spread and a 0.5 bp safety margin. Compare immediate observed quotes, 50 and 300 ms on identical intentions. Charge crossing and 2 bp per side as the main cost scenario, 0 and 5 as sensitivities. These are assumptions. Report break-even costs, missing exits, depth failures and path drawdown. No passive fills. Test 0.001 BTC / 0.01 ETH, stress at 10x. No trading account access.
- Select forecast by development MSE and trading policy separately by development net per scheduled decision, including staying flat. Require positive complete PnL on at least 3 of 4 development dates and in aggregate at both delays. Withhold an edge claim unless both assets improve with a positive lower bound across paired held dates and no missing exits. Treat even a pass as exploratory on sparse first-of-month samples. Max 110 fits total, fixed seed, no tuning. Stop on invalid causal inputs or replay mismatch. Review the archived solutions as hypotheses only.

**C76 COMPLETED.** 41,146,361 L1 updates, 100 fits, 16.68 s fit process. Exact export replay and a second run succeeded. Primary 2 s RMSE fell from 1.01233 to 0.98282 bps on BTC and 1.47502 to 1.44110 on ETH with the queue representation. Flow changed that to 0.98272 and 1.44143. Development chose flow on BTC and the delayed tree on ETH. All four policy selections stayed flat. No model exceeded the 2 bp per side plus observed spread and 0.5 bp hurdle. The delayed target did not rescue this. In a separate zero-fee sensitivity BTC 2 s flow averaged 0.451 bps after crossing at 50 ms, below a 4 bp round trip. ETH at that rule had missing exits. No evidence of executable net profit. Follow up by measuring the forecast/intent/crossing gap with fixed actions and a held-date bootstrap.

## C77 — 2026-12-12 16:03 MSK — Multi-series direct versus recursive paths

**PLANNED.** The daily C70–72 seasonal gains failed to generalize. Test sharing across series of the same frequency on the entire Hourly (414), Weekly (359) and Daily (4,227) partitions of M4. Use only the training files and three trailing disjoint validation horizons for selection. One final evaluation per series on the published test file. No test fine tuning. Compare against last value and the M4 seasonal lag, then the original winning submission 118 as a post-freeze reference on aligned IDs. The 5,000 series are a subset, with no competition rank claim.

- Fit one normalized direct multi-output ridge per frequency, versus a single-step ridge rolled forward. Both see the same training origins. Combine equally as in the direct/recursive idea from M5. Separately test a pooled multi-resolution representation and a nonlinear randomized-tree learner. All hyperparameters fixed. Retain the seasonal and constant controls. Include a weekly-repeat candidate for daily series. Compare by unweighted mean series MASE at official m=24/1/1. Aggregate per frequency, then also give the equal-series result. Calculate paired intervals by series, acknowledging dependence.
- Hypothesis: the pooled direct model beats seasonal naive on hourly. The pair improves over direct if recursion errors are complementary. The frequency-level minimum validation MASE among singles and fixed mixtures should improve over the seasonal control. Require positive lower bounds in at least two frequencies and no significant harm to make a transfer claim. Forecast ledgers and exact replay required. 48 fits with 4 restart slots. Treat generalization outside M4 as untested. No checkpoint pretraining.

C77 pre-fit check found one constant prefix on the first Daily validation cutoff. Its MASE is undefined. Retain the forecast, omit undefined denominators from that fold for every arm equally, report counts, and require valid scales for every final test row. One shared training window grid per fold, targets standardized by the input window only and clipped at ±8 standardized units. Compare direct/recursive pair, plus an equal triple of direct, pooled and forest. A trailing weekly-repeat baseline applies only when its configured cycle differs from the MASE period.

**C77 COMPLETED.** 48 fits in a 37.48 s fit subprocess. Exact bundle and CSV replay passed. The selector retained lag 24 on Hourly (1.1932), picked direct on Weekly (2.4850 versus 2.7773), and persisted on Daily (3.2784). Direct only reached 1.3278 hourly but would have lowered Daily to 3.1551. Equal direct/recursive was worse than direct in all three groups. The seasonal promotion condition cannot pass with two unchanged groups. Regrading the archived submission 118 on the same IDs gives 0.8930, 2.3559 and 3.4463 respectively. These are retrospective MASE comparisons, not official ranks. Investigate horizon-specific corrections to seasonal shapes. Keep the original result frozen.

## C78 — 2026-12-12 — Hourly shape, scale and delayed validation

**PLANNED.** The hourly C77 deficit suggests that level normalization alone loses relevant daily and weekly phase. Predict deviations from lag 24 using a single horizon-conditioned histogram model. Test 24-hour anchors alone versus adding 168- and 336-hour analogues, then a fixed mean. Compare with daily persistence, weekly persistence and their simple average. Fit and export the best mean validation MASE choice using three earlier 48-hour cutoffs. No post-test reweighting. Use identical input windows and anchor denominators for both learned variants. At most 8 fits plus 2 recovery attempts per group. Hourly M4 is explicitly post-inspection. For a transfer test, freeze the same method on ETTh1 and ETTh2 with seven columns each, testing the last 8 disjoint 48 h origins. No fitting on these eight horizons. Refresh only observed context. Compare daily persistence with selection on equal series/origins, group errors by time across both transformers. No universal promotion from a single family. Stop on any missing observation, gap or replay mismatch.

**C78 COMPLETED.** 24 fits in a 62.53 s subprocess. Validation chose the weekly variant on M4 Hourly and ETTh1, and the local variant on ETTh2. MASE moved from 1.1932 to 0.7804, 0.9562 to 0.8496 and 1.0672 to 0.8986 respectively. A raw prior-week copy lost on all three. This is post-inspection on M4 and a short transfer test on two related transformers. It supports conditioning a forecast on multiple periods, with no evidence about trading costs.

## C79 — 2026-12-12 — Receipt-aligned cross-asset forecasts and realized risk

**PLANNED.** Use the 16 previously inspected BTC and ETH futures dates for training, with the last four as one chronological development window. Freeze before testing the eight first-of-month UTC dates May–Dec 2025 on the same pair. Information is joined by receipt cutoff, never by next tick. Measure (a) two-second midpoint changes on the C76 grid and (b) the next minute's realized volatility from five non-overlapping 12-second log returns on a one-minute grid. Compare a fixed histogram regressor using own features with adding the other asset on the same complete rows. Include zero return and last realized volatility, and a matched price and queue ablation for transfer. Past 1, 5 and 15 minute volatility use only that day's observations. Choose forecast by validation RMSE, never by test.

A plausible mechanism is common market pressure affecting both books. Require positive lower paired 95% date-bootstrap differences on both assets per target before recommending cross-asset features. Also report two-sided costs on the exact same lower-threshold intentions at 50 ms and 300 ms, beside fee-aware actions. Unobservable exits invalidate portfolio PnL. Stay offline. Budget 24 fits plus four recovery attempts. Do not select or advertise a trading policy from this diagnostic.

**C79 COMPLETED.** 24 fits in a 14.05 s fit subprocess. Adding queue features reduced two-second forecast error on all eight new dates for both assets. Other-book information improved pooled two-second RMSE by 0.00103 bps on BTC and 0.00154 on ETH. Only the latter had a positive lower bound. Neither risk comparison supported a general cross-book gain. Validation-selected risk errors improved on last-minute realized volatility on every held date. With modeled fees the policy produced no orders. BTC's 1,731 lower-hurdle actions averaged +0.500 bp at 50 ms before fees, −3.500 after fees. ETH had 17 unpriced exits. Exclude incomplete outcomes from profitability claims. [Report](../benchmarks/system/TEMPORAL.md)

**C76–79 verification.** Repeating each run reused every fit. Independent checks matched exported models, forecast rows, benchmark IDs, MASE, quote-side selection, resolved counts and cashflows. The original C77 audit counted one floating-point tie as a daily win. The saved comparison now treats differences within relative 1e-12 and absolute 1e-14 as ties. No models or scores changed. The history-only interface reproduced all 5,000 C77 series, all 414 C78 Hourly paths, plus eight example market forecasts from the raw tapes.

**Integration verification.** The clean four-study replay repeated 196 fitted models and reproduced the stored panels and individual errors. The search interface now separates measured trial cards from source reviews. The additional binary ledger audit matched a hand-worked two-sided example including a partial execution and an unfilled request. No real binary fills were used to validate the new code. No trading account was accessed.
