# Campaign results

On 12 December, [C73](PIZZA.md) scored .69676 AUC on the official Random Acts of Pizza MLE-bench population. [C74](MLE-BENCH.md#measured-coverage) verified 18 threshold assignments across six tasks. [C75](RESEARCH-INDEX.md#search-while-planning-a-task) links successful and failed comparisons to method lookup. The benchmark tasks and the submission-deadline cohort have separate denominators.

The [submission-deadline scorecard](SCORECARD.md) supersedes the earlier closure-based selection for the ten-case audit. It covers ten verified plans and zero comparable official ranks. The early archive statistics below describe the first snapshot. See the [research index](RESEARCH-INDEX.md) for subsequent coverage.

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

### NOMAD 2018 scored Lite task

Composition-group development selected a shared periodic geometry recipe. It reduced RMSLE from **0.06154 to 0.05747** on the official Lite holdout and from **0.06760 to 0.05200** on the published 600-row test, using the same fitted models. The paired interval crossed zero on the 240-row Lite split. The official MLE-bench threshold grades both the control and the combined model as silver. The measured case is additional to the frozen recent-ten cohort. [Protocol, results and ranked pipelines](MLE-BENCH.md#nomad-2018-periodic-descriptors)

### Multi-target regression through the sealed workflow

C46 compares shared and independent ExtraTrees under the same split and tree-vote budget on two unrelated regression tasks. The shared model won two of three Energy Efficiency development panels. It lost all three on the NOMAD training population, principally on formation energy. All 48 development and held prediction files matched on repeat, and exported predictions retained contract target order. [Results and reproduction](../system/MULTI-TARGET.md)

### Detecting Insults scored Lite task

C48 reproduced the released 2,647-row test at the pinned MLE-bench checksums. The OOF selector chose an NB-weighted recipe on all three seeds. Its held AUC was **0.89858–0.89900**, with the unmodified TF-IDF control at **0.90414**. The official grader assigned the selected models the benchmark gold flag. The released test precedes Kaggle's final verification stage. [Controlled comparison and ranked pipeline](MLE-BENCH.md#detecting-insults-in-social-commentary)

### Aerial Cactus scored Lite task

C49 ran the image workflow and official grader on 3,325 held crops. The plain compact CNN achieved **0.99909–0.99937 AUC** across three seeds against **0.97709** from the color control. D4 input augmentation won every development comparison and worsened held AUC twice. The official scorer reproduced **1.00000** for the independently regraded Impulse artifact. [Matched comparison and research](MLE-BENCH.md#aerial-cactus-identification)

## Kaggriculture local tournament

Three policies played 432 total matches in the pinned official interpreter, across development and confirmation seeds, both seats, and four local opponents on confirmation. The same 719 callback turns, daily quotes, action-trace hashes and terminal balances reproduced in a second execution. Causal price smoothing made no difference to decisions and had higher next-harvest price error than the current quote on all three crops.

The selected marginal-volume policy increased confirmation win-equivalents from **87.50% to 89.58%**, with a seed-paired 95% interval of **−4.17 to +8.33 points**. All changes in win rate came against the fixed melon opponent, where 24 draws became 14 wins and 10 losses. The policy beat the denser adaptive control 24 times in both arms. The result measures play in the official simulator against the listed local opponents. [Frozen protocol](tasks/kaggriculture-c15.json), [replay and breakdown](reports/kaggriculture-c15-20261210.json), [official engine](https://github.com/Kaggle/kaggle-environments/tree/5a4a7282b5d49fca7eb72efac00aa3781ec780ec/kaggle_environments/envs/kaggriculture)

### C20 — Worker coordination and planting capacity

Five policies played **660 matches** in the pinned interpreter. Development ranked policies on six seeds and three opponents. Three hiring arms tied on development wins, and the preregistered bank-margin tiebreak selected two workers and a 15-plant cap. Confirmation used 12 distinct seeds, both seats and four different scripted opponents. Each policy played 96 confirmation matches.

| Policy | Wins / draws / losses | Win-equivalents | Mean bank margin |
|---|---:|---:|---:|
| Previous rolling-volume control | 26 / 20 / 50 | 37.50% | +76 |
| New routing, no hires | 24 / 0 / 72 | 25.00% | −3,138 |
| Same routing, one hire | 48 / 0 / 48 | 50.00% | +1,369 |
| Same routing, two hires, nine plants | 70 / 0 / 26 | 72.92% | +6,826 |
| Selected two-hire policy with 15 plants | 72 / 0 / 24 | 75.00% | +9,409 |

The selected arm passed the registered local gate. Its increase of **37.50 percentage points** versus the control was identical across all 12 seed-level aggregates, so the seed-only bootstrap interval is degenerate. The fixed opponent suite limits generalization. New routing alone lost 12.50 points. The second worker added 22.92 points relative to one worker at the same plant limit. Raising the cap added 2.08 points with a seed-paired interval of 0.00 to 6.25 points. Both two-worker variants lost all 24 games to the strongest flexible opponent. Raising the cap against that opponent worsened mean bank margin from −1,903 to −3,631.

A second run reproduced all 660 action hashes, daily quotes, outcomes, terminal balances and operation counts. The independent audit checked every outcome against its terminal banks. There were zero policy calls over the local one-second budget. The registered per-arm `crew.*.plants` values define the capacities (9 or 15). The inherited `dense_max_plants` field belongs to C15's separate `instant-dense` mode, which C20 does not instantiate. The tournament measures performance in the simulator against the listed scripts. [Registration](tasks/kaggriculture-crew-c20.json) · [Results and replay hashes](reports/kaggriculture-c20-20261210.json) · [Development traces](reports/kaggriculture-c20-development-20261210.jsonl.gz) · [Confirmation traces](reports/kaggriculture-c20-confirmation-20261210.jsonl.gz)

### C60 — Crop support and joint maintenance assignment

On the frozen 96-game confirmation panel per arm, expanding from three to five crops increased win-equivalents from 50.00% to 72.92% under both dispatch rules. Across the two menus, joint worker-to-tile assignment improved mean bank margins by about 98 and 58 coins, with zero change in wins. The selected variant still lost all 24 matches against the stronger joint, flexible rival. All 576 action and terminal-state receipts replayed. Comparison with five ranked solutions exposes further differences in replay labels, phase-conditioned policies and opponent coverage. [Matched experiment, ranked diagrams and reproduction](KAGGRICULTURE-RANKED-GRAPHS.md)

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

## ARC-AGI-2 object-relative synthesis

A frozen grammar added component selection, extraction, object arrangement, region fill and separator operations to the earlier array transformations. An experimental rule that searched for a different operation family for the second output made no change to the development candidates chosen for submission. Object-relative synthesis met the selection threshold of two additional development hits. It tied the control on both confirmation panels.

| Panel | Exact outputs | Whole-grid control | Object-relative grammar |
|---|---:|---:|---:|
| 160 newly assigned development tasks | 170 | 5 | 7 |
| 160 separate training-release tasks | 167 | 5 | 5 |
| Organizer's 120 public evaluation tasks, reused | 167 | 0 | 0 |

There were no timeouts. The candidate-pool oracle also had zero hits on the organizer-public panel. This indicates missing hypotheses in this implementation rather than a need to reorder its two attempts. A separate fitting process received only demonstrations and test inputs. The verified replay denied reference data and network access. All seven prediction receipts matched the earlier run and grading read the targets only after the outputs had been hashed.

ARC Prize reports **83.61%** at fifth place on the actual private test. The open results above use its output-level exact two-attempt metric on a separate population. The ARC-AGI-2 platform status reports disabled submissions. [Protocol](tasks/arc-agi-2-objects-c17.json), [measurements](reports/arc-agi-2-c17-20261210.json), [organizer's final scores](https://arcprize.org/blog/arc-prize-2026-results-analysis)

## Status for the ten deadline-selected cases

All ten frozen plans match their registered content digests and recorded zero tool calls. All ten cases have numerical evidence from local holdouts, organizer-open panels, a simulator, external component tests or published calibration logs. The main Gemma, Tour and RSNA knee cases have external component results. The requested original competition files remained unavailable. Zero of the ten have comparable official SuperML rankings. [Case ledger](cohort-status-20261210.json) · [Access receipt](reports/cohort-access-refresh-20261210.json)

### Ranked ARC-AGI-2 approaches

The [five solution graphs](ARC-SOLUTION-GRAPHS.md) compare published mechanisms with the earlier sealed plan. The exact final standings came from Kaggle's final leaderboard API. The graph extracts the strongest available evidence per node. The fifth-place source is the accessible snapshot of the organizer-linked notebook. The CLI did not retrieve the exact numeric script ID linked by the organizer.

The top-ranked pipelines use different sources of hypotheses and schedule inference adaptively. The winner ranks separately generated programs by demonstration checks, supplies competing candidates to a refiner, and allocates extra work to uncertain tasks. Tufa Labs balances progress across games under the total deadline. The third-place approach checks generated programs against demonstrations before reporting their grids. The fourth-place source uses independent Python tool calls with ready-made image operations. The fifth-place notebook shows additional sessions after processing every task. These are engineering differences visible in code or reports. Their scores combine multiple interacting changes. [Comparison](reports/arc-method-audit-20261210.json), [final top ten](final-arc-agi-2-top10-20261210.json), [winner's experiment report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf)

### Independent AlexNot comparison

On the exact same **167 evaluated outputs from 120 organizer-public ARC-AGI-2 tasks**, the unchanged AlexNot default solver hit **21 outputs (12.57%)**. The C17 object grammar hit **0**. The paired interval for the difference was **+6.82 to +19.66 percentage points**. AlexNot used about 859 seconds of elapsed time with four workers and accumulated 3,359 task-seconds. Four tasks exceeded the outer 55-second cap and received the registered fallback. The simpler solver used 2.76 seconds total. The comparison measures the systems with their registered budgets. It does not isolate a particular operator, establish the value of more compute by itself, or estimate private Kaggle rank. [Result receipt](reports/arc-agi-2-c18-20261210.json), [reference code and release](https://github.com/ncase/alexnot/tree/1dbeaf46a882b031f54f1c93ab7e24e07d47ba98)

## Sealed workflow from a single contract

The Electricity demonstration started from the pinned OpenML data and a chronological contract with a two-date gap. The fitting process used the prepared public partitions. A sandbox denied access to the original source file, held targets and network. The fitted pipeline connected four research mechanisms to 15 code observations in a locally rebuilt index, froze recipe selection, refit on 33,840 permitted rows, and exported a model and held probabilities. The independent grader measured **0.83731 AUC on 11,376 rows**. This is a local retrospective benchmark and an end-to-end execution check. [Contract](tasks/sealed-electricity.json), [evaluation and artifact hashes](reports/sealed-electricity-20261210.json), [OpenML source](https://www.openml.org/d/151)

## Source snapshot for the sealed workflow

The index used in the sealed run contains **1,139 source files from 754 competitions** and **4,381 source observations**, with 148 attributed placements. At that snapshot the resumable Kaggle collector had inspected 975 of 3,271 registered competitions. The snapshot includes pinned author code from ARC and preserves the earlier sources and rankings. [Coverage receipt](coverage-harvest-975-20261210.json), [pinned author repositories](source-repositories-arc-ranked-20261210.json)

## C19 — Transfer of budgeted search

The reference screened all eight LightGBM configurations for 96 rounds. Racing started all eight at 48 rounds and advanced four, then two. Both used exactly **768 screening iterations** and a fresh 192-round fit per finalist, with identical data and features. Separate held-label grading and a replay confirmed all six prediction files.

| Family | Repeat | Uniform AUC | Racing AUC | Paired 95% interval for racing gain |
|---|---:|---:|---:|---:|
| Electricity | 173 | 0.77435 | 0.76910 | −0.01183 to +0.00169 |
| Electricity | 491 | 0.86785 | 0.87646 | +0.00346 to +0.01461 |
| Bank Marketing | 173 | 0.81118 | 0.81088 | −0.00434 to +0.00435 |
| Bank Marketing | 491 | 0.80288 | 0.80149 | −0.00602 to +0.00354 |
| MagicTelescope | 173 | 0.93112 | 0.93125 | −0.00269 to +0.00301 |
| MagicTelescope | 491 | 0.93097 | 0.92847 | −0.00527 to −0.00007 |

No family met the requirement of a positive interval on both repeats. One MagicTelescope trial showed a credible regression. Screening wall time was about 16.6 seconds for racing and 13.8 seconds for uniform allocation in total. The tested schedule therefore stays experimental. This comparison covers a fixed grid and allocation policy on three datasets. [Registered experiment](tasks/search-racing-c19.json), [held scores, runtime and prediction receipts](reports/search-racing-c19-20261210.json), [successive halving background](https://jmlr.org/papers/v18/16-558.html)

## C24 — Independent audit of the Gemma Paper Track evidence

Replayed **1,350 published calibration episodes** over **150 tasks in 11 repositories**. The scorer checked every strict verdict against working-tree success and the explicit-submit flag, and paired comparisons on the same task IDs. A second execution reproduced the report byte for byte. [Protocol](tasks/gemma-trace-audit-c24.json) · [Audit receipt](reports/gemma-trace-audit-c24-20261210.json) · [Author paper and data](https://github.com/Aeterna-Data-AI-ML-Research/Kaggle-Gemma-4-Developer-Agent-Competition/blob/2b40e525eabfe29d0c812e371d459da20ea0af96/PAPER.md)

| Contrast | Working-tree results | Watched outcome |
|---|---:|---|
| 1,024 versus 4,096 thinking tokens on the same recorded seed | 48/150 in both | 9 gains and 9 losses on different tasks, paired interval −6.0 to +5.3 percentage points |
| Additional test gate on top of clock notices | 48/150 versus 50/150 | Paired interval −6.0 to +3.3 points |
| Repository-held selection versus fixed D69 | 46/150 in both | Changed outcomes for 20 tasks, with 10 gains and 10 losses |

The strict-submit advantage associated with clock notices was **+8.67 points** with the alternate-seed reference and **+5.33 points** with the alternate-temperature reference. The latter interval included zero. Each reference differs on a recorded setting, so both contrasts remain descriptive. The selection comparison uses logged temperature metadata. For example, the paper glossary calls the low-scale arm greedy and the episodes record temperature 0.2. The two-arm experiment across seeds uses configurations with matching recorded temperatures. It gave 46/150 versus 46/150 in one direction and 46/150 versus 47/150 in the other, so neither selection rule met the registered gate. The logs have 774 entries above the nominal virtual-time cap. Those entries still contribute their published outcomes.

This is a numerical result on public third-party calibration logs for the paper track. It supports conclusions about measurement and candidate selection on that panel. The separate authorized Kaggle file probe returned HTTP 403 for `tasks.jsonl` in the main Gemma contest, along with the requested training files for Airline, Tour and knee MRI. The robotics and paper competition listings show a placeholder `NOTE.md`. [Official starter data description](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent/input) · [Access receipt](reports/cohort-access-refresh-20261210.json)

## C25 and C26 — From rendered occupancy to real video motion

C25 executed the perception component from the frozen robotics plan. It compared a raw reference, brightness normalization, consecutive-frame persistence, and shape features based on the largest connected foreground region. It chose the normalized-shape branch and locked thresholds using eight development sessions. The two held panels had 12 separate sessions and 504 clips each. Each candidate made a decision on 432 clips per panel. Abstentions on labeled clips counted as missed labels, and 12 indeterminate clips per panel contributed to coverage only. [Frozen blind plan](receipts/case-05.json) · [C25 protocol](tasks/robotics-occupancy-c25.json) · [C25 receipt](reports/robotics-occupancy-c25-20261210.json)

| Panel | Raw reference | Normalized reference | Normalization and shape |
|---|---:|---:|---:|
| C25 rendered held | 0.64424 | 0.89595 | 0.93506 |
| C25 rendered stress | 0.61228 | 0.88965 | 0.93295 |
| C26 CDnet office, 92 clips | 1.00000 | 0.49727 | 1.00000 |
| C26 CDnet pedestrians, 50 clips | 0.93487 | 0.87709 | 0.91751 |
| C26 CDnet backdoor, 100 clips | 0.81205 | 0.70760 | 0.83890 |
| C26 all 242 clips, pooled macro-F1 | 0.92773 | 0.85918 | 0.93141 |

On C25, the paired 95% session-bootstrap intervals for normalized shape versus the raw baseline were **+0.24349 to +0.34358** and **+0.26260 to +0.38203**. Persistence alone failed to improve either panel. Adding it to normalization lowered the point estimate in both panels. Shape without normalization also underperformed the raw baseline.

C26 kept the fitted weights and thresholds and initialized the camera references from the first 128 unlabeled frames. It defined clip labels from motion in the center crop on three CDnet videos. The combined method eliminated four false-clear decisions in the pooled panel and increased false-occupied decisions from 13 to 16. The overall gain was **+0.00368 macro-F1**. The predeclared transfer gate did not pass because one scene tied and one regressed. The public dataset measures annotated motion. The original competition judged complete robotics projects. These experiments score the software perception component only. [C26 protocol](tasks/cdnet-occupancy-transfer-c26.json) · [C26 receipt](reports/cdnet-occupancy-transfer-c26-20261210.json) · [CDnet 2014, Wang et al.](https://www.cv-foundation.org/openaccess/content_cvpr_workshops_2014/W12/papers/Wang_CDnet_2014_An_2014_CVPR_paper.pdf) · [Robotics contest](https://www.kaggle.com/competitions/build-with-ai-smart-automation-robotics-and-vision)

Two executions in each campaign produced identical registered predictions and grades. During the verified executions, predictions ran with annotation and network access denied. [Reproduction commands](README.md#reproduce-perception-and-camera-transfer)

## C30 — Expression windows on held chromosomes

C30 implemented the published blind plan's raw linear control, window summaries, and nonlinear learner on an external Roadmap E047 archive of human-cell measurements. The labeled reference joined **18,437 autosomal genes** with five marks at 100 bins each. The archive had 20,343 count windows. The registered comparison excluded 913 non-autosomal windows and 993 autosomal windows with no matched finite expression measurement. It verified that the five mark tables used identical gene keys, bin identifiers and coordinates. [Frozen plan](receipts/case-03.json) · [C30 protocol](tasks/tour-expression-c30.json) · [Public Roadmap mirror](https://www.kaggle.com/datasets/mariamali12/deepchrome-e047-counts) · [DeepChrome study](https://doi.org/10.1093/bioinformatics/btw427)

| Model and input | Mean held-chromosome AUC | Pooled OOF AUC |
|---|---:|---:|
| Logistic regression, raw ordered bins | 0.90602 | 0.90580 |
| Logistic regression, bins and regional summaries | 0.90602 | 0.90580 |
| Shallow boosting, raw ordered bins | 0.91390 | 0.91419 |
| Shallow boosting, bins and regional summaries | 0.91594 | 0.91608 |

Five folds held out whole chromosomes. Each fold defined high expression using the median RPKM of its training chromosomes, then applied the same threshold to the holdout. The pooled OOF score is descriptive because the thresholds vary by fold. Each learner used the same fold-local imputation and scaling. The 20 fits took 37.93 seconds in summed single-thread fit and serialization time.

The summaries' paired effect was **−0.000002** for logistic regression and **+0.00204** for boosting. The respective unadjusted 95% chromosome-bootstrap intervals were **−0.000024 to +0.000021** and **+0.00045 to +0.00378**. With the raw inputs unchanged, switching to boosting added **+0.00788 AUC** with a paired interval of **+0.00556 to +0.01026**. The boosting summary improved 14 of 22 chromosomes and its largest loss versus raw boosting was **0.00425 AUC** on chromosome 19. The coordinate index was ascending for all windows, so the benchmark used symmetric regions without assigning transcription direction. [Full effects, fold receipts and predictions](reports/tour-expression-c30-20261210.json)

Two executions reproduced all 20 model hashes, all five prediction file hashes and the independent grades. Fit and export replay ran with the original archive, the active fold's held targets, every other fold's directory and network access denied. This result measures transfer within the external E047 dataset. The competition's population and official ranking remain unavailable. [Reproduction commands](README.md#reproduce-the-chromosome-held-expression-ablation)


## C31 — Slice aggregation on external KneeMRI examinations

On the Manjaro server, the four arms completed three group-held folds with two seeds and identical update counts. The source supplies 917 sagittal volumes for 909 exams. The frozen protocol takes the first series for each exam and keeps exact duplicates together, leaving 908 pixel groups and 226 positive exams. It assesses ACL tears from one series. The competition evaluated 12 findings in multi-series studies. A single outside-fit dataset is insufficient to establish generalization across patients, hospitals or acquisition protocols. [C31 protocol](tasks/rsna-acl-kneemri-c31.json) · [KneeMRI dataset](https://zenodo.org/records/14789903) · [RSNA evaluation](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/overview)

| Fixed input and pooling | Pooled outside-fit ACL AUC, seed 41 | Seed 79 |
|---|---:|---:|
| Center slice, mean | 0.53495 | 0.53366 |
| Center slice, attention | 0.51169 | 0.56025 |
| Adjacent slices, mean | 0.54383 | 0.53745 |
| Adjacent slices, attention | 0.55452 | 0.54565 |

None of the four registered effects had a positive paired interval for both seeds. Adjacent slices with mean pooling gained 0.00888 and 0.00379, with both intervals crossing zero. Attention on center slices changed sign across seeds. The tested small encoder and training budget produced weak discrimination, so the results do not resolve more capable anatomy-restricted or multi-series approaches.

The post-hoc pair decomposition separates within-fold ranking from comparisons between independent model fits. Cross-fold pairs made up 66.7% of the pooled metric. At seed 41, adding attention to center slices improved the within-fold pair-weighted AUC from 0.58255 to 0.60548 and reduced cross-fold AUC from 0.51121 to 0.46492. The second seed left within-fold AUC almost unchanged at 0.59906 and 0.59905. This diagnostic explains where the pooled reversal appeared. It leaves the frozen primary metric and decision unchanged. The separate prediction scales motivate evaluating calibration on fit-only subpartitions before another pooled ranking comparison. [Aggregate scores, partition and checks](reports/rsna-kneemri-c31-20261210.json)

The Linux launcher denied network access, the original source, the current held targets and the directories for the other folds during fit. Each exported checkpoint reproduced its held probabilities. Three runs reproduced the prediction file hashes, all 24 exported model hashes and the independent grades. The last run fixed a truncated plan digest in the protocol metadata. The frozen split, fits and scoring logic stayed identical. [Reproduction commands](README.md#reproduce-the-kneemri-slice-model-comparison)

### Ranked RSNA approaches

The frozen SuperML plan proposed adjacent slices and sequence-aware fusion. The 3rd- and 10th-place solutions used adjacent slices. The 10th-place solution also used sequence-aware fusion in one branch. The major gap was target construction. All three inspected teams generated training targets using reports and images, then predicted from images at test time. The public notebook from Team Kangaroo shows how the classifier uses physical geometry and localized visual evidence, with additional supervision used only during training. Adjacent-slice input is still architecture-dependent. The winning team reported that its 2.5D variant failed to improve its recipe, while the other two teams used adjacent slices. These are author reports about distinct systems. [Source-linked graphs](RSNA-SOLUTION-GRAPHS.md) · [Team Kangaroo report](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/1st-place-solution) · [DataTech report](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio) · [MEJAL report](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution)

The fifth-place release shows a separate engineering mechanism. It validates prediction alignment, adds rank-blended specialists by target and falls back to a checked base prediction when the packaged result fails. That permits a fixed fault-injection test and a separate base-only score. [Fifth-place inference notebook](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference)

All ten official placements and team identifiers are recorded from the provider. Mechanism evidence covers four teams. The first- and fifth-place graphs include eleven source-pinned nodes in total. The other six teams have standings only in this audit. [Final standings](rsna-c31-scoreboard.json) · [Reference deltas](reports/rsna-c31-method-delta-20261210.json) · [Organizer announcement](https://www.rsna.org/news/2026/november/2026-ai-challenge-winners)


## C32 — Locate Python edits from a frozen repository snapshot

The main Gemma blind plan proposed lexical retrieval, a lookup in embeddings and fixed-budget graph expansion before generating a patch. C32 tests the first two changes on **50 ordinary functional issues from seven SWE-bench Verified repositories**. Every issue uses its exact base commit. The input budget is eight files with at most 512 analyzer tokens of source per file. The primary metric is the mean per-issue fraction of edited Python source files found. The manifest excludes test files and patches that add or delete files. A separate audit confirmed that all 63 positive paths were indexed. [Blind plan](receipts/case-01.json) · [Frozen protocol](tasks/gemma-localization-c32.json) · [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)

| Retrieval policy | File recall | Issues with every edited file found | Paired recall change vs BM25 |
|---|---:|---:|---:|
| BM25 | 61.00% | 28/50 | — |
| BM25 + snapshot-local LSA | 68.33% | 32/50 | +7.33 pp [−3.33, +19.05] |
| BM25 + static import neighbors | 57.33% | 26/50 | −3.67 pp [−16.00, +8.04] |
| BM25 + LSA + import neighbors | 65.33% | 30/50 | +4.33 pp [−8.67, +17.86] |

LSA gains came from xarray and SymPy. Without an explicit edited file path in the issue description, recall was 56.58% for BM25 and 62.28% with LSA across 38 issues. This was a post-hoc check. Import expansion reduced recall by 3.00 points when added to LSA, and no repository improved in that comparison. Graph construction and reranking added 80.33 seconds of cumulative per-snapshot wall time on the first run, while LSA added 10.32 seconds on the same host. Neither change passed the registered promotion gate. [Per-repository scores, costs and intervals](reports/gemma-localization-c32-20261210.json)

The two server runs finished retrieval in 74.4 and 79.1 seconds with two workers. They reproduced prediction bytes and independent grades. The fitter used the query text, pinned source files and a separate network namespace. A probe verified that the original dataset and held targets in both run directories were unreadable. [Reproduction commands](README.md#reproduce-file-localization-on-open-repository-snapshots)

Gemma's official score is the share of hidden issues whose submitted patches pass validation. C32 evaluated file retrieval and did not generate or test patches. The organizer's data listing was accessible, while the listed harness readme returned HTTP 403 and the documented public task path returned 404 when requested through the CLI. The official final standings are retained as reference. [Access receipt](reports/gemma-access-refresh-c32-20261210.json) · [Final standings](reports/gemma-final-references-20261210.json) · [Organizer scoring](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview)

## C40 Airline satisfaction on the recovered competition training mirror

The recovered S6E10 CSVs match the names and exact byte lengths in the official file list. The public mirror is pinned by commit and content hashes. Kaggle supplied no checksum for cross-provider byte comparison. The fit process used the three CSV files as data and did not execute mirror code. The recipe follows the first controlled hypothesis from the frozen anonymous plan. The other plan hypotheses remain separate. [Protocol](tasks/airline-s6e10-c40.json) · [Frozen anonymous plan](receipts/case-07.json)

| Fixed LightGBM recipe | Development fold 1 | Fold 2 | Fold 3 | Held AUC |
| --- | ---: | ---: | ---: | ---: |
| Ordered ratings | 0.956555 | 0.957712 | 0.957540 | 0.957267 |
| Native unordered categories | 0.956409 | 0.957854 | 0.957363 | 0.957344 |

Both arms used the same 150,000 labeled rows per development fit, the same tree budget, and the complete 524,726-row outer development partition for refit. The held panel has 174,909 rows. Native categories won one development fold. The registered selection kept ordered ratings. The held paired difference was +0.000077 with a post-hoc 95% row-bootstrap interval of [−0.000139, +0.000262]. This single split supports retaining the ordered control for this recipe. [Measured receipt](reports/airline-c40-20261210.json)

The frozen selection also refit on all 699,635 available training rows and exported a probability for each of the 299,844 unlabeled IDs. The two outer models, held predictions, full-data model and submission reproduced byte-for-byte across isolated runs. Final standings and hosted test outcomes were outside fitting. This export has no official score or ranking. [Reproduction](README.md#reproduce-airline-satisfaction-from-the-pinned-csv-mirror) · [Final reference standings](airline-c40-final-top10.json)

After locking the recipe, the winner audit found a class-conditional generative branch and aligned OOF logit stacking beyond the planned raw-tree baseline. Both entered the idea catalog as separately testable hypotheses. [Solution comparison](AIRLINE-SOLUTION-GRAPH.md)

## C41 — Test class-conditional likelihood as an alternative ensemble member

A follow-up to the [Airline solution graph](AIRLINE-SOLUTION-GRAPH.md) implemented two inexpensive alternatives to sequence likelihood. Discrete naive Bayes assumes conditional independence between fields. Tree-augmented naive Bayes learns a maximum spanning tree using conditional mutual information and estimates one additional parent per field. Both use the same fit-only binning, bounded categorical dictionaries and explicit missing state. The conditional tables back off to class marginals. The full language-model, source-pretraining and order-averaging pipeline is outside this experiment. [Friedman, Geiger and Goldszmidt](https://link.springer.com/article/10.1023/A:1007465528199) · [GReaT](https://arxiv.org/abs/2210.06280)

The [registered protocol](tasks/conditional-transfer-c41.json) fixes four model fits per split. Each blend uses the same primary booster and one additional model. The same-family control uses a second booster with a different seed. Individual members contribute equally through percentile scores computed against an unlabeled calibration fold. The exported percentile mapping can score one incoming row independently. AUC uses the same held rows and paired DeLong intervals. For sources with duplicate feature rows, a group bootstrap checks sensitivity to within-group dependence. [DeLong et al.](https://pubmed.ncbi.nlm.nih.gov/3203132/) · [Evaluation receipt](reports/conditional-transfer-c41.json)

| Family | Seed | Held rows | Two boosters | Booster + independent counts | Booster + conditional tree | Conditional-tree delta, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Airline | 131 | 174,909 | 0.95785 | 0.95188 | 0.95129 | −0.00656 [−0.00693, −0.00619] |
| Airline | 541 | 174,909 | 0.95643 | 0.95049 | 0.95049 | −0.00594 [−0.00631, −0.00556] |
| Bank Marketing | 131 | 11,302 | 0.79878 | 0.78891 | 0.79991 | +0.00113 [−0.00295, +0.00520] |
| Bank Marketing | 541 | 11,303 | 0.80047 | 0.78878 | 0.79494 | −0.00553 [−0.00987, −0.00119] |
| MAGIC Telescope | 131 | 4,755 | 0.93450 | 0.91207 | 0.92861 | −0.00589 [−0.00878, −0.00300] |
| MAGIC Telescope | 541 | 4,767 | 0.93531 | 0.91787 | 0.93512 | −0.00019 [−0.00285, +0.00247] |
| German Credit | 131 | 250 | 0.73905 | 0.75528 | 0.74156 | +0.00251 [−0.04029, +0.04532] |
| German Credit | 541 | 250 | 0.82160 | 0.83345 | 0.78617 | −0.03543 [−0.06834, −0.00252] |

The conditional likelihood helped its independent-count parent on Marketing and Telescope. That improvement did not translate to a repeatable advantage against two boosters. The registered gate required positive lower bounds in both repeats in at least two confirmation families, with no credible regression. Zero families passed and three confirmation panels had negative upper bounds. The duplicate-group bootstrap preserved the verdicts for the four panels it covered. The two Airline estimates use already exposed contest-training data. The two seeds per source share some rows, so report each repeat without treating them as independent studies.

Training plus calibration scoring on the 160,000-row Airline fit took about 0.7 seconds for the conditional tables and 3.5–3.6 seconds for the extra booster on the measured Mac. The equal budget counts model fits. Timing and actual AUC are reported separately. The experiment leaves the default recipe bank unchanged.

Across two isolated runs, all 32 model files, eight prediction files and independent metric values reproduced exactly. The second fit also denied the first run directory and grade report.
A final run after making the optional benchmark imports lazy reproduced the same 32 model files and eight prediction files on the frozen panels.

## C42 — Evaluate OOF logit stacking against two fixed means

The [Airline winner graph](AIRLINE-SOLUTION-GRAPH.md) motivated a binary logistic head on out-of-fold logits. The original stacking papers motivate training the combiner on fit-excluded predictions. This comparison uses three fixed SuperML recipes and no source pretrained weights. It evaluates a standardized L2 logistic head, an equal probability mean and an equal logit mean. All three use the same three full-development refits for held inference. The head costs nine additional base-model fits and one logistic fit. [Wolpert](https://doi.org/10.1016/S0893-6080(05)80023-1) · [Breiman](https://doi.org/10.1023/A:1018046112532)

The fixed contracts assign identical feature rows to the same group on unordered tasks. Electricity keeps complete days in chronological order and omits two dates at each relevant split. The OOF stack omits the initial warmup where there is no past fit. The normal workflow enforces class and row alignment, fit and validation exclusion, per-fold checksums and a hard 13-attempt cap. The audit reconstructs the cached OOF streams and checks that every exported member reproduces its checkpoint's probabilities. [Protocol](tasks/oof-stack-c42.json) · [Reproduction](README.md#reproduce-the-oof-logit-stack-comparison)

| Family | Registration | Held rows | Probability mean AUC | Logit mean AUC | OOF stack AUC | Stack vs logit mean, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Airline | 307 | 9,000 | 0.94958 | 0.95022 | 0.95219 | +0.00197 [+0.00045, +0.00339] |
| Airline | 919 | 9,000 | 0.95138 | 0.95215 | 0.95528 | +0.00312 [+0.00183, +0.00461] |
| Phoneme | 307 | 1,348 | 0.94578 | 0.94791 | 0.95714 | +0.00923 [+0.00508, +0.01286] |
| Phoneme | 919 | 1,349 | 0.95348 | 0.95559 | 0.96139 | +0.00580 [+0.00245, +0.00926] |
| Bank Marketing | 307 | 11,306 | 0.79299 | 0.79310 | 0.79505 | +0.00194 [−0.00218, +0.00505] |
| Bank Marketing | 919 | 11,304 | 0.80402 | 0.80541 | 0.80726 | +0.00184 [−0.00176, +0.00515] |
| Electricity | 82% prefix | 9,552 | 0.74138 | 0.74213 | 0.76507 | +0.02294 [+0.00168, +0.04242] |
| Electricity | Full prefix | 11,376 | 0.85201 | 0.85344 | 0.84452 | −0.00892 [−0.01537, −0.00072] |

Airline used a fixed stratified sample of 36,000 rows from the contest train mirror as development evidence. Phoneme passed both means in both registrations. Bank Marketing gains were inconclusive. The Electricity comparison reversed between the two historical origins. The gate required two confirmation families and no credible regression. One family passed and one comparison regressed, so the stack remains an opt-in comparison policy. The grouped splits preserve identical feature rows. They do not establish external speaker or customer identities. The Electricity task is a retrospective classification benchmark. [Full evaluation receipt](reports/oof-stack-c42.json)

A post-hoc diagnostic selected the strongest single member by pooled OOF AUC and scored it on the already frozen held rows. On Phoneme it chose Extra Trees, which beat the stack by 0.00152 and 0.00216 AUC. On Airline it chose the histogram booster, which was within 0.00024 of the stack on both splits. On Bank Marketing the stack beat that diagnostic single model by 0.00360 and 0.00427. This exposes the difference between learning to downweight weak ensemble members and adding value beyond a strong single member. The diagnostic did not change the registered promotion decision.

For the Electricity comparisons, the grading interval resamples seven-date blocks. The opposite signs make this result unsuitable as authority for learned blending in chronological deployment. Transfer to another time series requires distinct training origins and a control chosen using past data alone.

Independent preparation, isolated retraining and grading reproduced all 24 prediction streams, eight OOF head artifacts and 24 serialized refit checkpoints. The combined joblib model bundles were not byte-identical across processes. Held forecasts reproduced exactly from each bundle. The chronological full-prefix run also resumed with no new fits.

## C43 — Select aggregation on nested development splits

C42 found wins over two fixed blends that did not always beat an OOF-selected single model. C43 tests one fixed decision rule across four binary AUC sources. Within each development evaluation fold, the temporary head learns from a calibration partition inside the fold's training boundary. The base models predicting the evaluation rows are refit on the fold's complete training partition. The choice uses the mean of fold-level AUCs and prefers the simpler rule within 0.001 of the best. This keeps the fold being scored out of the entire fitted pipeline. The selected rule and the controls then use three shared full-development refits. The final head learns from all supported OOF predictions. [Protocol](tasks/aggregation-transfer-c43.json) · [Nested evaluation study](https://doi.org/10.1186/1471-2105-7-91)

| Source | Held rows | Development choice | Best development single | Probability mean | Logit mean | OOF stack | Chosen AUC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MAGIC | 4,751 | Stack | .93858 | .93072 | .93243 | .93985 | **.93985** |
| Spambase | 1,141 | Histogram boosting | .98481 | .98469 | .98448 | .98490 | **.98481** |
| Electricity | 11,376 | Stack | .84066 | .85155 | .85296 | .84393 | **.84393** |
| Occupancy | 9,752 | Probability mean | .99184 | .99542 | .99563 | .99658 | **.99542** |

On the development benchmark, MAGIC improved by 0.00128 AUC over the selected single recipe (paired 95% interval [0.00005, 0.00232]). No confirmation family passed the preregistered gate. Electricity lost 0.00903 to the equal logit mean (interval [−0.01536, −0.00047]). The selected mean on Occupancy lost 0.00117 to the stack (interval [−0.00434, 0.00020]). The single tree booster on Spambase was close to all comparators. [Evaluation and reproduction receipt](reports/aggregation-transfer-c43.json)

One Occupancy development window had a single class and could not score AUC. The earliest usable temporary head was calibrated on 360 rows with 280 positive examples, using base models fit on 729 earlier rows with 16 positive examples. Its two tree coefficients were negative in logit space. On the next development window, the temporary stack scored 0.07669 AUC. The later temporary head scored 0.99982. Its tree coefficients were positive, as were the corresponding weights of the final OOF head. The reversal identifies a failure mode of the calibration pipeline and leaves the benefit of coefficient constraints untested.

The measured procedure used a maximum of 25 fits per source and 18 for Occupancy. The experiment evaluates the selector and four controls on fixed shared refits. The learning costs include the extra calibration fits. Each source contributes one held population. The Electricity source was previously studied in C42. Occupancy uses the later published test from the same setting, with eight calendar dates as bootstrap units. [Occupancy data and original split](https://doi.org/10.24432/C5X01N)

A fresh isolated replay reproduced all 24 prediction streams bit-for-bit, the frozen choices and every held metric. The serialized model bundles had different bytes. Both sets of bundles reproduced their predictions exactly on reload. The learned selector remains a benchmark procedure.

## C44 — Constrain the sign of OOF logit weights

C43 exposed a temporary Occupancy head that inverted two useful tree scores after a severe change in calibration support. C44 isolates the coefficient bound. Both arms use the same standardized binary log loss, L2 strength, initialization, free intercept and L-BFGS-B solver. The constrained arm keeps every coefficient nonnegative. Published regression results motivate the constraint. Claims about binary AUC or chronological transfer require their own comparisons. [Fixed protocol](tasks/nonnegative-stack-c44.json) · [Breiman](https://doi.org/10.1023/A:1018046112532)

The fresh study checks three sources through the normal sealed workflow. Both heads see byte-matched OOF predictions and reproduce identical test probabilities for each of the three base refits. The temporal tasks use successive cutoffs and evaluate an exact future measurement against a preregistered binary threshold. The retail task groups identical features and removes PageValues. [Appliances source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) · [Beijing source](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) · [Shoppers source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

| Panel | Held rows | Development-selected single AUC | Probability mean | Logit mean | Signed head | Nonnegative head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Appliances · 75% prefix | 3,744 | .83036 | .87012 | .86825 | .86943 | .86943 |
| Appliances · full prefix | 4,855 | .81370 | .83378 | .83422 | .83179 | .83179 |
| Beijing · 75% prefix | 7,950 | .89120 | .89301 | .89266 | .89307 | .89307 |
| Beijing · full prefix | 10,575 | .89931 | .90024 | .90036 | .90108 | .90108 |
| Shoppers | 3,078 | .77343 | .78367 | .78377 | .78381 | .78381 |

The signed head assigned positive coefficients to every member on every fresh panel. The AUC gap from imposing the constraint was at most 0.00000004, from near-ties on the full Beijing prefix. Neither head demonstrated a reliable gain over the equal logit mean. No family passed the preregistered promotion gate. Each arm used 13 fit attempts. The household estimates had four and five weekly bootstrap units, and the two chronological prefixes within a source share training history. [Matched report](reports/nonnegative-stack-c44.json)

The frozen C43 stress replay reproduced 0.07669 AUC for both the original and the matched unrestricted head. Restricting signs set the two negative tree coefficients to zero and raised AUC to 0.99238. The probability mean scored 0.99739 and the logit mean scored 0.99611 on that window. This supports sign constraints as a guard against inversions in the examined failure. Evidence for active constraints in fresh regimes is still missing.

All 30 exported prediction files across ten arms reproduced exactly in a fresh fit that also denied previous labelled copies and results. The completed full-prefix Beijing arm resumed with its original 13 attempt receipts. The previously sealed C42 Electricity bundle also passed exact export reload under the updated implementation.

## C50 — Separate external source density from supervised rates

Forecasts from related source data can improve a target-domain model. Exact-value counts can carry useful information even when the source's labels do not transfer. C50 compares four fixed LightGBM recipes on the synthetic populations from two recent Playground contests, Fraud S6E11 and Airline S6E10. All four arms use identical stratified holdout assignments, 180,000 fit rows, 250 boosting rounds and the same category mappings. Both fit repetitions are reported. Preprocessing aligns the schemas and discards IDs. It removes 17 exact source rows whose feature fingerprints appeared in Airline's contest training data and finds zero exact overlaps in Fraud. The original source tables contribute counts and labels to the relevant arms. The held labels stay outside the fit process. [Frozen protocol](tasks/source-lookups-c50.json) · [Code hypothesis](https://github.com/jamesaycheese/kaggle-credit-card-fraud/blob/d8f2db42efbb3e5a4d640131b191a2f0ee2a2e65/fraud_blend.py#L116-L128)

| Dataset | Seed | Raw AUC | Source counts | Counts and rates | Counts and permuted rates | Rates minus counts, paired 95% |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Fraud | 425 | 0.944686 | 0.945306 | 0.944072 | 0.944212 | −0.001234 [−0.002266, −0.000202] |
| Fraud | 731 | 0.941233 | 0.941902 | 0.941179 | 0.941526 | −0.000722 [−0.001698, +0.000254] |
| Airline | 425 | 0.957471 | 0.957674 | 0.958222 | 0.957671 | +0.000548 [+0.000281, +0.000815] |
| Airline | 731 | 0.957055 | 0.957488 | 0.958145 | 0.957442 | +0.000657 [+0.000391, +0.000922] |

Fraud has 174,990 held rows with 2,922 positives in each repeat. Airline has 174,909 with 77,585 positives. The real source rates improve all three matched contrasts in both Airline repeats. Fraud's label-free counts top the AUC comparisons twice, with intervals overlapping zero against raw. Its average precision changes direction across repetitions. The transfer gate across both families failed. The fit phase spent about 16–19 seconds per four-arm comparison on the Mac. The isolated seed-425 repeat recreated all eight model digests and both prediction tables byte for byte. The inferred mechanism is contingent on two labeled sources, two synthetic target datasets and one booster. This comparison uses contest training data, after the solution-source review. It does not update either official ranking. [Reports with coverage, metrics, SHA256 and fit budgets](reports/source-lookups-c50.json)

The frozen rows are regenerated from the file digests in the protocol, the Kaggle source archives, and the same Airline mirror pinned in C40. Use the protocol's local filenames. The trial uses macOS isolation for fit and replay. [Airline mirror receipt](tasks/airline-s6e10-c40.json)

```bash
pip install -r ml_system/requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m benchmarks.campaign.source_lookup_transfer \
  benchmarks/campaign/tasks/source-lookups-c50.json /path/to/inputs /path/to/output
```
