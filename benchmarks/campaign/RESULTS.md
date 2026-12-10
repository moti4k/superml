# Campaign results, 10 December 2026

## Coverage and task access

- The official Meta Kaggle catalogue yielded **13,095 competition records**. **3,272** met the snapshot's criteria of a verified final leaderboard, closure by the cutoff and at least ten teams. The latest ten form one frozen benchmark cohort.
- **Nine anonymous plans** were committed by Codex. The event audit found zero tool calls. The tenth case was an offensive agent-security challenge and was kept in the cohort as an excluded execution case. No competition's author code appeared in the corresponding blind prompt.
- Static analysis indexed **219 code files** across **28 contests**, including **49 distinct attributed placements**, **489 code observations** and **32 identified technique IDs**. Four source snapshots came directly from public Kaggle notebooks. The collector attempted one more pinned notebook version; Kaggle CLI did not return it. Seven Python units could not be parsed and two source receipts lacked a supported notebook structure. [Catalogue](cohort-20261210.json), [code counts](code-coverage-20261210.json), [notebook receipts](notebook-coverage-20261210.json), [blind plans](receipts/)
- Authentication and user acceptance unlocked the Credit Card Fraud archive. The Airline Satisfaction training archive still returned 403 after rechecking. The original airline data was available separately and was used for a source-only experiment. Two other small competition downloads also returned 403. The two large code and microscopy competitions need dedicated compute and verifiers. Judged tracks require organizer evaluation rather than AUC. [Access](access-20261210.json), [download receipt](downloads-20261210.json)

## Credit Card Fraud

The official training file contains **699,960 rows**. A fixed local holdout contains **174,990 rows**, with no role in the first recipe selection. This is a holdout drawn from official training data. The official Kaggle test labels remained with Kaggle.

| Experiment | ROC AUC | Evaluation |
|---|---:|---|
| LightGBM control, fit capped at 180,000 | 0.94146 | Fixed local holdout |
| LightGBM 75% + logistic regression 25%, same cap | 0.94334 | Same local holdout. Paired gain interval +0.00128 to +0.00244 |
| XGBoost raw / XGBoost with cross-fitted target means | 0.94186 / 0.94228 | Same local holdout. The encoded variant lost on all three development folds; the local paired interval spans zero |
| Frozen 75/25 blend, development fit on 524,970 rows | **0.94523** | Same local holdout, change in fit size only |
| Replace the linear component with a spline additive model | 0.94543 | Exploratory local holdout. Development gain +0.00016 fell short of the registered +0.00050 gate |

The two-generation first search promoted the blend after it won on all development folds. Increasing the histogram leaf budget weakened pooled development AUC. Subsequent target-statistics and spline experiments retained the incumbent because their measured development results fell short. The figure in bold is the accepted model's measured local score. The full-data export refit the same recipe on all 699,960 labeled rows and produced **299,984** test probabilities aligned to the official sample file. Its score requires the platform's held evaluator. [First search](reports/s6e11-42.json), [target-encoding ablation](reports/s6e11-xgb-42.json), [scaling and export](reports/s6e11-scale-42.json), [additive ablation](reports/s6e11-additive-42.json)

On the original synthetic fraud source the independent local holdout favored the additive baseline, moving from 0.84971 to 0.91106 AUC after the selection. This source experiment removed fields with ambiguous availability, including the provided external scam-attempt indicator. On the original airline source the neutral boosted model stayed selected at 0.99502 AUC. The official synthetic airline competition has a different population and its own score. [Fraud-source receipt](reports/fraud-source-42.json), [airline-source receipt](reports/airline-source-42.json)

## What the public and final leaderboards measured

Matched **3,769 teams** across the official leaderboard exports by team ID, with complete overlap. Spearman correlation of scores was **0.8741** across all teams. The top tens shared **zero** teams and the top hundreds shared **six** teams. Team records can use different submissions on the two boards. This shows disagreement between the two selection outcomes at the top and leaves paired same-submission correlation unmeasured.

The official final top-10 cutoff was **0.94975 AUC**. A local score on train-derived holdout rows cannot be placed against that cutoff. Kaggle staff say late scoring can exist without modifying final rankings. Require confirmation of the scored subset before reporting a hypothetical rank. No Kaggle submission occurred in this campaign. [Final top ten](final-s6e11-top10.json), [matched-board analysis](reports/s6e11-rank-transfer.json), [Kaggle late-scoring explanation](https://www.kaggle.com/competition-hosting/403715)

## What reviewing participant code added

| Source | Evidence and consequence |
|---|---|
| Blinded S6E11 plan | Independently proposed shallow category-aware boosting, nested smoothed encodings and an initial check of actual timestamp availability. The source review later found a direct implementation of the encoding idea. This is mechanism overlap, without evidence of matching the top-ten score. [Frozen plan](receipts/case-02.json) |
| S6E11 open implementation | Public code uses several tree families and cross-fitted categorical label summaries; the author also reports experiments using original-data lookups. SuperML tested the encoding separately with XGBoost and no additional labeled source. It did not clear the development gate. The author's leaderboard result and score changes retain their original scope. [Author repository](https://github.com/jamesaycheese/kaggle-credit-card-fraud), [pinned code](https://github.com/jamesaycheese/kaggle-credit-card-fraud/blob/d8f2db42efbb3e5a4d640131b191a2f0ee2a2e65/fraud_blend.py) |
| S6E11 high-public notebooks | One archived notebook contains separate logistic and boosted families. Other files focus on rank combination or a second validation split. Their public notebook scores are used for discovery; the index leaves final team ranks unspecified unless verified. [Notebook example](https://www.kaggle.com/code/asteriospanoras/s6e11-lb-0-95799-will-the-top-survive-private), [notebook snapshot receipts](notebook-coverage-20261210.json) |
| S6E10 winner and comparison author | The winner's source shows stratified fold construction, tabular foundation model paths and stacking. It reports private AUC 0.96318 for the combined result and 0.96314 for the team's 27-component bundle. Another author reports a matched local gain from route summaries. Test those mechanisms separately, including a split that puts entire route IDs outside fit and a baseline without external labels. They remain untested on official S6E10 data in this campaign. [Rank-one author repository](https://github.com/cdeotte/kaggle-playground-solutions/tree/e5a03fffe08a8904feb40c66b85142abb1ec6cc7/s6e10_airline_satisfaction), [comparison author](https://github.com/tdn2708/kaggle-airline-satisfaction) |

The first freeze yielded nine prospective plans, one trained tabular task and two separate source evaluations. Verified top-ten replay results remain at zero. Further promotion requires repeat wins on independent task families with compatible evaluators.

## Submission deadline correction

The first catalogue selection used the latest date among the entry's submission and model-delivery fields. In several cases this did not match the ordinary submission deadline. Orbit Wars, for example, has an October model date in Meta Kaggle and a July submission cutoff in the organizer's overview. The chronological benchmark now defaults to the submission deadline. The original freeze is retained as a cohort of recorded closures. [Organizer's Orbit Wars timeline](https://www.kaggle.com/competitions/orbit-wars/overview), [submission-deadline cohort](cohort-submission-deadline-20261210.json)

The submission-deadline cohort introduces ARC-AGI-2, ARC-AGI-3, knee MRI and Kaggriculture. The same six sealed plans were reused for overlapping tasks and four new plans were recorded. **All ten tasks in the corrected cohort now have source-blind plans.** This is evidence that the system can formulate hypotheses across task types. It provides no top-ten ranking evidence. [Ten matched plan receipts](cohort-submission-deadline-receipts.json)

## Simulation and program search

- **Orbit Wars, supplemental simulation.** The staged policy moved from nearest-first static expansion to projected orbital positions. On new seeds and seats it won **42 of 48** simulated matches against the fixed opponents, versus **32 of 48** for the nearest-first control. The official starter earned a 29.17% win-equivalent rate in its matched panel, where ties count as .5. The orbital candidate won four of eight four-player games against the stronger static production opponents. These tests use the official interpreter locally; the contest used rating-based matchmaking. The winning team reported self-play reinforcement learning at a very different training scale. [Local replay receipt](reports/orbit-20261210.json), [winning author writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin)
- **ARC-AGI-2, corrected cohort.** The shape and recoloring search solved **2 of 131** development outputs, compared with zero for direct geometric transforms. It solved **0 of 167** outputs in the organizer's 120-task open evaluation. Two-step composition added cost without adding development hits. The result rejects the simple transform vocabulary as a competitive solver and motivates a materially different object-level program vocabulary. [Exact-match receipt](reports/arc-agi-2-20261210.json), [organizer's dataset](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49)

## Expanded technique index

The expanded snapshot indexes **533 source files from 167 contests**. Kaggle supplies 182 files from 118 contests. DrivenData supplies 351 files from 49 contests. The static analysis records **1,701 observations for 47 techniques**. It locates 144 distinct placements, including 46 first places and 98 places from second through tenth. This is partial coverage of the available placements. Two source structures were unsupported and 26 code units did not parse. [Coverage receipt](coverage-expanded-20261210.json)

The first broad Kaggle batch stopped on HTTP 429. Collection resumed at three-second request intervals and reached **108 notebook snapshots** from 123 inspected contests in the frozen 3,271-contest queue. Those snapshots are unranked and include 12 declared input references. The additional DrivenData archive supplied 206 files pinned to the organizers' archive commits. Its multi-contest practice repository was omitted to preserve contest identifiers. The Codabench catalogue contributed **1,654 metadata entries**. [Kaggle snapshot receipts](harvest-sources-20261210.json), [DrivenData commit list](source-repositories-drivendata-20261210.json), [Codabench API documentation](https://docs.codabench.org/latest/Participants/User_Participating-in-a-Competition/)

The next 240 inspected Kaggle contests added **179** public notebooks. The combined index now covers **712 sources across 341 contests**, with **2,625 code observations** and **49** technique IDs. The 363 inspected Kaggle contests returned 287 notebook snapshots, 70 empty scoped searches and 6 searches without eligible code. The resumable ledger has 2,908 pending contests at this snapshot. [Merged coverage](coverage-harvest-363-20261210.json), [New snapshot receipts](harvest-next-20261210.json)

## Independent transfer checks

| Policy | Held-out evidence | Decision |
|---|---|---|
| Equal averaging of calibration-fitted component percentiles | Phoneme lost **0.02017** and **0.01823** AUC, with both paired intervals below zero. One Spambase seed also showed a regression. Both Madelon intervals span zero. | Retain equal probability blending for this recipe. [Six trials](reports/rank-transfer-openml-20261210.json) |
| Calibration-selected tree weight against a fixed 75% LightGBM blend | The policy retained 75% in five of six trials. The one change improved Credit-g from **0.78750** to **0.80190**, with paired gain interval **−0.00635 to +0.03650**. The second Credit-g seed produced an exact tie. | Scope remains experimental. [Six trials](reports/weight-transfer-openml-20261210.json) |

Both experiments use pinned OpenML datasets from three families apiece. The first experiment reproduced all six held prediction digests. The promotion gate requires positive paired intervals at both seeds in at least two families and no credible regression. Neither recipe passed.

## ARC-AGI-3 interactive evaluation

The anonymous plan proposed frame-history novelty and shallow transition routing. On 12 public development environments, plain frame novelty scored **0.03980** on the SDK's 0–100 scale and reached two levels in 24 runs. Uniform actions, history novelty and history with graph routing each scored **0.03841** and reached one level. The graph took **zero** routes. The comparison measures the implemented exploration policy. A separate diagnostic measures how often the search is called.

Plain novelty stayed selected. On the other 13 public environment IDs it completed zero levels in 26 runs with 384 calls apiece. The full replay reproduced **122** action traces and scorecard results. Kaggle's verified final top-ten cutoff is **53.01** on the separate private competition population. The offline result is a baseline measured by the organizer's SDK on public environments. [Local scorecard receipt](reports/arc-agi-3-c12-20261210.json), [Kaggle final list](final-arc-agi-3-top10.json), [organizer's final results](https://arcprize.org/competitions/2026)

A follow-up moved up to 48 grid clicks onto observed colored components without increasing the action budget. It improved development from **0.03980** to **0.29486**, with three levels instead of two. Both policies scored **0** on the reused confirmation panel. Counting action types before click coordinates enabled 739 graph searches, with zero usable frontier routes. The original graph made zero search calls. Neither change was accepted for transfer. [Follow-up receipts and diagnostics](reports/arc-agi-3-c13-20261210.json)

## Standardized MLE-bench replay

The official Spaceship Titanic preparation reproduced all four published file checksums. SuperML trained on 7,823 prepared public rows. The frozen CSVs were graded on **870** rows by the pinned MLE-bench accuracy function in a separate process. The fit sandbox denied access to the private labels and raw source file. A second fit reproduced the four prediction SHA256 values. [Reproducible report](reports/mle-spaceship-20261210.json), [official checksums](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/spaceship-titanic/checksums.yaml)

| Recipe | Overall accuracy | 355 held passengers in seen groups | 515 held passengers in unseen groups |
|---|---:|---:|---:|
| One-hot logistic regression | 77.59% | 79.72% | 76.12% |
| Neutral frequency-based boosting | 78.97% | 81.41% | 77.28% |
| SuperML with selected domain features | **81.95%** | **81.69%** | **82.14%** |
| Same model with training-group label correction | 81.03% | 79.44% | **82.14%** |

The fitted domain-feature recipe improved over the neutral policy by **2.99 percentage points**. The group-paired 95% interval was **+0.91 to +5.40 points**. The group-label correction changed only rows with a known training group, where accuracy fell by 2.25 points. The measured difference covers the whole selected feature recipe on this task.

Published reference results for this task include **81.9%** from MESH, **82.2%** from AIDE with Thompson sampling, and **80.91%** from MLE-STAR in its DS-Agent comparison. MESH reports the same development task and held-row count. Checksum verification covers our run. The reference reports contribute task-level figures under different trial counts and compute budgets. This comparison covers one development case. Kaggle returned 403 when fetching the archived Spooky Author Identification training file for a scored main-suite case. [MESH Table 2](https://arxiv.org/html/2612.00733v1), [AIDE comparison](https://arxiv.org/html/2608.10424), [MLE-STAR Table 9](https://arxiv.org/html/2506.15692v3)

## Kaggriculture local tournament

Three policies played 432 total matches in the pinned official interpreter, across development and confirmation seeds, both seats, and four local opponents on confirmation. The same 719 callback turns, daily quotes, action-trace hashes and terminal balances reproduced in a second execution. Causal price smoothing made no difference to decisions and had higher next-harvest price error than the current quote on all three crops.

The selected marginal-volume policy increased confirmation win-equivalents from **87.50% to 89.58%**, with a seed-paired 95% interval of **−4.17 to +8.33 points**. All changes in win rate came against the fixed melon opponent, where 24 draws became 14 wins and 10 losses. The policy beat the denser adaptive control 24 times in both arms. The result measures play in the official simulator against the listed local opponents. [Frozen protocol](tasks/kaggriculture-c15.json), [replay and breakdown](reports/kaggriculture-c15-20261210.json), [official engine](https://github.com/Kaggle/kaggle-environments/tree/5a4a7282b5d49fca7eb72efac00aa3781ec780ec/kaggle_environments/envs/kaggriculture)

## Blind mechanism audit

Two high-reasoning plans were committed before inspecting ranked Eedi and NFL Contact Detection solutions. The comparison covers ranks 1–5 on both, plus Eedi rank 8. The result identifies stage-specific gaps and defines controlled follow-ups. An official SuperML competition score is unavailable for both tasks. [Analysis](FAST-AUDIT.md), [diagrams](FAST-AUDIT-GRAPHS.md), [verified standings and similarities](reports/fast-audit-20261210.json)

### C16 — Supervised BEIR reranking

A fixed candidate pool, equal negative counts, the same lexical features and the same logistic scorer isolate the sampled negatives. The two released test splits contain 300 SciFact queries and 648 FiQA queries. The hard-only training arm reduced nDCG@10 relative to random negatives from the same pool on both seeds and both collections.

| Data | Lexical nDCG@10 | Random within the pool, seeds 41 / 83 | Five nearest negatives, seeds 41 / 83 | Candidate recall@50 |
|---|---:|---:|---:|---:|
| SciFact | 0.61567 | 0.65568 / 0.66005 | 0.58253 / 0.58253 | 91.02% |
| FiQA | 0.18511 | 0.05581 / 0.05561 | 0.04625 / 0.04625 | 40.28% |

All four paired 95% intervals for the hard-versus-random change are negative. The FiQA lexical control also clearly exceeds both learned rerankers on the same shortlist. The experiment retains the retrieval-only baseline and records candidate recall before the second stage. The negative result applies to this supervised lexical reranker with potentially unjudged candidates, and does not resolve how mixed negatives affect an embedding model. All ten ranking hashes and metrics were reproduced. [Registered recipe](tasks/beir-hard-negatives-c16.json), [pinned data and exact scores](reports/beir-hard-negatives-c16-20261210.json), [BEIR](https://github.com/beir-cellar/beir)

## Source collection during the blind audit

A read-only snapshot of the continuing Kaggle catalogue pass recorded 704 inspected contests out of 3,271. Of these, 534 had an eligible notebook snapshot. The merged Kaggle and DrivenData static index contains **959 sources from 584 competitions** and 3,715 method observations. This measures indexed code coverage. The ranked mechanism audit above is a separate manual analysis. The rebuilt SQLite database passed its integrity check. [Coverage receipt](coverage-harvest-704-20261210.json)
