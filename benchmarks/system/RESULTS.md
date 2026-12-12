# Numerical evaluation

[C70–C72](ORIGINS.md) tested daily forecasting on eight sources and 32 origins. Seasonal validation helped on births and hurt on bridge traffic. On the initial data, fitting an annual blend on recent windows improved three of four point estimates. On four new sources the same rule improved one, tied one and worsened two. It failed the registered transfer check.

[C68](STABILITY.md) used 144 shared fits on six further datasets. A stability veto prevented one harmful replacement and rejected two improvements. Relative to the existing selection, one panel improved, one regressed and ten tied. The 36 scores and their paired comparisons can be recomputed from per-group sums.

[C66 and C67](DISTINCT.md) covered four further datasets and nine panels. Removing similar first-fold forecasts changed two shortlists and zero held forecasts. Trying every equal pair improved one text score slightly, increased error on one later time window and tied seven times. Neither policy became a default.

The [C65 transfer trial](BALLOT.md) covers 274 fits on three additional datasets. Balanced proposals tied the existing Guided predictions on question classification and hourly forecasting, with mixed results on ring counts. Neither positive transfer nor a default change was established.

The [C61–C64 planning and transfer trials](SKILL-CHOICE.md) compare two instruction snapshots and isolate added retrieval. The initial 7.06 percentage point gain on vehicles became a tie under three further balanced option orders. On comments the gain changed sign. On hourly consumption retrieval increased error in all four arrangements of the same benchmark. Keep the current defaults.

## Earlier seven-dataset benchmark

SuperML completed 14 runs, covering seven data sets and two seeds. Five tasks use public mirrors of Kaggle training data. Two use original UCI archives. The benchmark draws its own held rows from available labeled data. It measures generalization under the specified split and has no Kaggle public/private leaderboard grade.

The plain control uses one regularized linear model. Neutral and guided each screen up to four candidates, take three to development CV, and use the same ensemble rule. Neutral uses stable registry order. Guided reorders candidates using task and development profile flags. Both use the same held rows and seeds. FLAML uses those rows and development fold memberships with a 30-second/40-iteration search cap, LightGBM, random forests and extremely randomized trees. The CPU allowance is shared in spirit, while the budget units differ.

## Seed 42

| Task and metric | Linear control | Neutral search | Guided search | FLAML |
|---|---:|---:|---:|---:|
| Titanic accuracy ↑ | .77729 | **.82533** | .80349 | .80786 |
| House Prices log RMSE ↓ | .13312 | .12651 | **.12645** | .12833 |
| Amazon Employee Access AUC ↑ | .84262 | **.85968** | .84262 | .84042 |
| UCI Bike Sharing RMSLE ↓ | 1.02082 | .35973 | .37336 | **.33212** |
| UCI SMS Spam AP ↑ | .97356 | **.98384** | **.98384** | — |
| Spaceship Titanic accuracy ↑ | .79872 | .79508 | **.81011** | .80282 |
| Disaster Tweets F1 ↑ | .74694 | .75096 | **.75128** | — |

## Seed 137

| Task and metric | Linear control | Neutral search | Guided search | FLAML |
|---|---:|---:|---:|---:|
| Titanic accuracy ↑ | .77626 | .79909 | .80365 | **.81279** |
| House Prices log RMSE ↓ | .12787 | **.12566** | .13787 | .13262 |
| Amazon Employee Access AUC ↑ | .85197 | **.86521** | .85352 | .85562 |
| UCI Bike Sharing RMSLE ↓ | 1.02082 | .36051 | .37336 | **.35954** |
| UCI SMS Spam AP ↑ | .97140 | **.98139** | **.98139** | — |
| Spaceship Titanic accuracy ↑ | .78309 | .78936 | **.80903** | .79830 |
| Disaster Tweets F1 ↑ | .75644 | .76152 | **.76171** | — |

## Findings

- **Default policy.** Neutral beat the one-model control in 13 of 14 runs and split the 10 FLAML comparisons 5–5. Guided split the 14 comparisons against neutral 6–6 with two ties. The [promotion gate](promotion-result.json) rejected the guided policy on its predefined panel. It showed repeat regressions on Amazon and Bike and no credible transfer win on the original gate panel. Neutral is the default export, and guided remains available for targeted experiments.
- **A reproducible domain feature bundle.** On Spaceship Titanic, guided selected the same boosted cabin-and-expense recipe twice. Its paired accuracy gains over neutral were **+.0150 [+.0036, +.0271]** and **+.0197 [+.0077, +.0330]**. On the first seed, the held comparison uses the same boosting learner with and without the bundle. On the second seed, the held neutral comparator is a blend. Pooled OOF scores from the matched boosted recipes were .80699 vs .79344 and .80873 vs .78922. Individual feature contributions remain unmeasured.
- **Representation depends on the text task.** Character TF-IDF was selected on both SMS Spam splits and improved AP over word features by about .010 on each. Disaster Tweets selected mixed representations. Guided versus neutral on held F1 showed only small differences, with both paired intervals spanning zero. Stemming was much weaker in SMS screening; it remains a plausible component for other corpora.
- **A weaker individual candidate can improve an ensemble.** In Amazon, the neutral policy retained ExtraTrees. The neutral blend beat guided at both seeds by .01706 and .01169 AUC. In Bike, the raw ExtraTrees recipe ranked below the best booster alone in development, but its presence in neutral's blend coincided with lower held RMSLE at both seeds. The comparison also changes policy candidates, so it leaves the exact independent ExtraTrees contribution unisolated.
- **Where the evidence weakens.** The seed-42 House Prices edge for guided was approximately .000056 log RMSE with a paired interval spanning zero. The other seed favored neutral. Bike's two seeds reuse the same chronological holdout, so its intervals characterize uncertainty across dates on one historical panel. The bootstrap does not account for every choice made while designing the benchmark.
- **Execution.** All 14 runs completed with no failed model fit in the reproduced panel. The first development invocation stopped at an unsupported ARFF parser and omitted FLAML because its optional dependencies were absent. Both issues were corrected and the panel was rerun. [Machine-readable results and timing](results.json), [journal](../../experiments/journal.md)

The [research comparison](RESEARCH.md#other-systems) records the OpenScience CLI probe and comparison scope for AIDE and MLAgentBench. OpenScience could not access its model without a connected provider.

## 10 December — reserving model families

The new policy keeps a linear model, a histogram booster and ExtraTrees in the four-candidate budget. A fourth slot is chosen by the profile. Seoul and Metro are new sources. Amazon, the first Bike archive and Spaceship were already evaluated when designing this policy.

| Task and metric | Neutral, seeds 42 / 137 | Guided, seeds 42 / 137 | Family reservation, seeds 42 / 137 |
|---|---:|---:|---:|
| Amazon AUC ↑ | .85968 / .86521 | .84262 / .85352 | .85968 / .86521 |
| Bike RMSLE ↓ | .35973 / .36051 | .37336 / .37336 | .35973 / .36051 |
| Spaceship accuracy ↑ | .79508 / .78936 | .81011 / .80903 | .79508 / .78936 |
| Seoul Bike Sharing RMSLE ↓ | .65191 / .65878 | .73479 / .73479 | .67966 / .68775 |
| Metro Interstate Traffic RMSE ↓ | 481.616 / 481.669 | 481.915 / 481.915 | 481.616 / 481.669 |

Family reservation matched neutral on Metro and had a repeat regression on Seoul. On Seoul, neutral kept frequency encoding in its blend, while reservation spent that slot on the calendar variant. On the first Bike archive, the roster included a valuable ExtraTrees alternative that guided had dropped. These outcomes reject a universal rule to prefer extra families or to prefer a particular kind of preprocessing. [Full results](results-diverse.json), [promotion decision](promotion-diverse-result.json)

The two new tasks use chronological date blocks and weather at observation time. Their scores describe volume estimation with known weather. A deployment that predicts ahead needs its own evaluation with weather forecast inputs. [Seoul source](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), [Metro source](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)

## 10 December — profile only fields available to the base model

The raw input included reserved identifier-like fields used only by domain feature recipes. On the two Spaceship splits the largest raw categorical column had 4,888 and 4,896 values; the largest one used by the base model had 3. That difference had given generic frequency encoding the fourth slot ahead of cabin and expense engineering.

The corrected profile puts the domain recipe in the experimental family reservation roster. It recovers Spaceship accuracy of **.81011 / .80903**, compared with **.79508 / .78936** under the same policy with the raw profile. On Titanic the corrected guided results rise to **.82096 / .81279**, up from **.80349 / .80365**. Corrected family reservation on Titanic scores **.81223 / .79452**, below neutral at both seeds. The correction aligns routing with the actual base inputs. These reused splits cannot independently confirm a general search policy.

The CLI defaults to the corrected base profile. The historical benchmark rows above retain their original ordering for audit. [Corrected profile and matched reruns](results-profile.json)

## C22 — Budgeted sealed execution

Both workflows received the same labeled source and held rows. The new workflow reused the prepared development folds and recorded model-fit attempts before they started. It exported the selected solution and its matched baseline for independent grading. The previous workflow used an additional inner holdout and its fit counts include those otherwise unused refits.

| Task | Held rows | Metric | Previous score | New score | Matched baseline | Previous → new fits |
|---|---:|---|---:|---:|---:|---:|
| OpenML Electricity | 11,376 | AUC | 0.83731 | 0.85259 | 0.83731 | 9 → 9 |
| Spaceship Titanic | 2,196 | Accuracy | 0.81239 | 0.81011 | 0.79872 | 19 → 9 |
| UCI SMS Spam | 1,410 | Average precision | 0.98384 | 0.98384 | 0.97356 | 13 → 9 |

The new path made **27 fits across the suite**, versus **41** previously, within the ten-fit ceiling for each task. Electricity gained about 0.01528 AUC by selecting a linear/tree blend. Spaceship's single boosted model lost about 0.00228 accuracy against the previous blend. SMS selected the same character n-gram recipe and preserved the score. The paired interval for the Spaceship change was −0.01036 to +0.00680. The second run reproduced every score and all nine prediction file digests across legacy, selected and baseline exports. These local panels have no corresponding official leaderboard score. The fit limit counts attempts, and wall time also depends on the number of examples and estimator chosen. [Protocol](sealed-v2-protocol.json) · [Run and replay receipts](sealed-v2-results.json) · [Reproduction](README.md#replay-the-budgeted-sealed-workflow)

## C23 — One executable idea at a fixed screening budget

The two arms shared the data, fold manifests, control recipe, six development fits and a maximum of eight fit attempts per run. The evidence arm replaced the guided challenger only when a catalog card had both satisfied prerequisites and an available local implementation. All fits and export checks ran with source files, held labels and network denied. Both versions used the same independently graded holdout.

| Task | Metric | Guided 42 / 137 | Evidence 42 / 137 |
|---|---|---:|---:|
| Bike Sharing | RMSLE ↓ | 0.59558 / 0.59558 | 0.81847 / 0.81847 |
| Metro Interstate Traffic | RMSE ↓ | 496.03 / 496.03 | 920.02 / 920.02 |
| SMS Spam | AP ↑ | 0.98384 / 0.98139 | 0.98230 / 0.98038 |
| Disaster Tweets | F1 ↑ | 0.75777 / 0.76459 | 0.75128 / 0.75917 |
| Amazon Access | AUC ↑ | 0.84262 / 0.85713 | 0.84262 / 0.85197 |
| Spaceship Titanic | Accuracy ↑ | 0.81011 / 0.80233 | 0.81011 / 0.80233 |

The catalog changed ten shortlists. Nine obtained a lower point estimate and one reproduced the original predictions. Four forecast intervals excluded zero. The remaining intervals included zero. Spaceship had no eligible new recipe and preserved the guided predictions exactly on both seeds. The case identities and day-based holdouts are shared across seeds for the chronological tasks.

The registered promotion gate failed. Replacing the calendar boosting recipe with a calendar linear model changed the learner as well as which hypothesis could advance. A matched calendar-feature ablation would keep the learner fixed. C23 also does not isolate a contribution from adding word features to a potential ensemble, since the text shortlist affects which ensembles are available. The catalog records these results against the specific recipe bindings.

A CSV-schema check revealed that the provisional Amazon input had interpreted numeric roles as quantities. The sealed loader now preserves explicitly categorical values as strings. The panel was rerun on source-faithful types under the original protocol. The forecast and text prediction hashes reproduced after the fix. [Protocol](evidence-vs-guided-20261210.json) · [Per-case scores, artifacts and technical audit](evidence-vs-guided-20261210-results.json) · [Reproduction](README.md#compare-executable-evidence-against-guided-screening)

## C27 — One command from contract to independently graded report

The workflow reproduced the registered C22 scores, paired intervals, and selected and baseline prediction digests on all three earlier cases. Each run attempted nine fits under a limit of ten. Both model exports reproduced their frozen predictions exactly. A second run on each case preserved the report and consumed zero new fits. The grouped integration test rejected a changed CSV before launching any phase. The macOS run probed denial of the source CSV, held targets and network for fitting and export verification. [Protocol](workflow-c27-protocol.json) · [Results and fingerprints](workflow-c27-results.json)

| Local panel | Metric | Selected | Control | Attempts | Phase wall time |
|---|---|---:|---:|---:|---:|
| Electricity, chronological | AUC ↑ | 0.85259 | 0.83731 | 9 | 9.11 s |
| Spaceship, passenger groups | Accuracy ↑ | 0.81011 | 0.79872 | 9 | 7.45 s |
| SMS, duplicate groups | Average precision ↑ | 0.98384 | 0.97356 | 9 | 10.65 s |
| Offline scikit-learn demonstration | RMSE ↓ | 53.20424 | 53.20424 | 8 | 8.04 s |

These are local holdouts. The workflow preserves the model-selection behavior in C22. The demonstration kept the linear control after screening. In a clean Python 3.12 environment, it reproduced the same held predictions using only the main ML requirements. The seven development fits and one refit spent about 0.20 seconds combined. Process startup, data preparation and independent checks dominate elapsed time at that size. The reported wall time excludes dependency installation. [Run and resume instructions](README.md#run-or-resume-from-one-contract) · [scikit-learn dataset](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html)

## C28 — Isolate calendar representation from learner choice

The preregistered ablation used the same outer training rows, four calendar inputs and chronological test rows within each dataset. Ridge and histogram boosting each had a raw control and a cyclic calendar arm with unchanged learner settings. A fifth arm added one categorical hour-by-working-day feature to Ridge. Each arm made one fit and used only calendar values known at the forecast origin. The Bike Sharing and I-94 panels reproduced both opposing forecast predictions from C23 exactly. Seoul Bike Sharing was a separate source for this experiment. [Protocol](calendar-factorial-c28.json) · [Machine-readable comparisons](calendar-factorial-c28-results.json)

| Chronological holdout | Rows | Metric ↓ | Ridge raw | Ridge cyclic | Ridge hour × day type | Boosting raw | Boosting cyclic |
|---|---:|---|---:|---:|---:|---:|---:|
| Capital Bikeshare | 4,328 | RMSLE | 1.18596 | 0.81847 | 0.62346 | 0.59399 | 0.59558 |
| I-94 traffic | 13,445 | RMSE | 1798.17 | 920.02 | 555.88 | 495.39 | 496.03 |
| Seoul Bike Sharing | 2,184 | RMSLE | 2.25594 | 2.19011 | 2.21287 | 2.26486 | 2.23185 |

On the two C23 panels, the cyclic features improved Ridge, while the paired intervals for their effect on boosting crossed zero. Substituting cyclic Ridge for cyclic boosting reproduced losses of **0.22290 RMSLE** on Capital Bikeshare and **423.99 RMSE** on I-94. Holding the learner fixed reverses the interpretation of that shortlist result.

The hour-by-working-day feature had a positive paired gain against raw Ridge on all three panels. The 95% block intervals were **0.50972 to 0.61124 RMSLE**, **1157.14 to 1323.06 RMSE**, and **0.02289 to 0.08771 RMSLE**, respectively. The I-94 hour-profile Ridge remained **59.86 RMSE** worse than the cyclic tree, with a paired loss interval of **28.62 to 90.32 RMSE**. Fit and serialization of the interaction branch took **0.010–0.034 seconds** per dataset, about **18–19× faster** than that tree on this host. The shortlist promotion criterion failed. The result supports keeping the interaction as a cheap experimental candidate against its own Ridge control.

The evaluator resampled 26, 67, and 13 blocks of seven observed dates. Scores use the existing raw-row populations, so the measured uncertainty is scoped to these chronological panels. The receipt includes separate working-day and nonworking-day errors. Two verified processes reproduced prediction and model digests after incorporating the interaction into the exported pipeline. Fitting ran with real source archives, original CSVs, held labels, and network denied. [Reproduction](README.md#isolate-calendar-features-from-the-learner) · [UCI Capital Bikeshare](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [UCI I-94](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) · [UCI Seoul](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)

## C29 — Keep the guided challengers when screening a matched idea

The two policies shared three screening slots, three development folds and a ten-fit limit. The alternative kept the first two guided candidates and used the remaining slot for an applicable idea with its same-learner parent already in the kept prefix. The same final selector could choose any screened candidate or eligible blend in either arm. Both policies completed **126 development fits**. Export required **37** additional fits for guided and **35** for paired evidence. Fit and export verification ran with source files, held labels and network denied. [Protocol](paired-evidence-c29.json) · [Execution and reproduction](README.md#compare-a-protected-evidence-slot)

| Local panel | Metric | Guided 42 / 137 | Paired evidence 42 / 137 |
|---|---|---:|---:|
| Capital Bikeshare | RMSLE ↓ | 0.59558 / 0.59558 | 0.59558 / 0.59558 |
| I-94 traffic | RMSE ↓ | 496.03 / 496.03 | 496.03 / 496.03 |
| Seoul Bike Sharing | RMSLE ↓ | 2.20177 / 2.20177 | 2.21287 / 2.21287 |
| SMS spam | AP ↑ | 0.98384 / 0.98139 | 0.98337 / 0.98139 |
| Disaster Tweets | F1 ↑ | 0.75128 / 0.75917 | 0.75662 / 0.76261 |
| UCI labeled sentiment | F1 ↑ | 0.81766 / 0.82466 | 0.81831 / 0.82094 |
| Amazon Access | AUC ↑ | 0.84262 / 0.85197 | 0.84262 / 0.85197 |
| UCI Adult | AUC ↑ | 0.92552 / 0.92425 | 0.92552 / 0.92425 |
| Spaceship Titanic | Accuracy ↑ | 0.81011 / 0.80277 | 0.81011 / 0.80277 |

Paired evidence offered a distinct recipe in 16 of 18 comparisons. Eleven final prediction sets were identical, three point estimates improved and four declined. Every paired interval contained zero. The two abstention checks reproduced Spaceship predictions exactly. The promotion rule remained unmet. Seed repetitions share the chronological forecast populations. [Scores, exports and matched effects](paired-evidence-c29-results.json)

On Seoul, the new hourly-profile Ridge beat its raw parent in the first fold and became the strongest individual finalist. Its blend with the guided tree improved pooled OOF RMSLE by **0.03955**. It lost to the single model on two of three development folds, so the unchanged blend rule selected the single. The guided arm kept its Ridge-and-tree blend, which had lower held error by **0.01110 RMSLE**. The preserved shortlist therefore leaves a separate selection and combination problem. [Seoul selection diagnostics](paired-evidence-c29-results.json)

The second execution reproduced all 36 policy scores and all 72 selected or baseline prediction digests. Fifty-one exported model files matched byte for byte. The other 21 were text models. Their in-memory fingerprints agreed after removing scikit-learn's process-specific stop-word consistency cache from the inspection copies. The stored exports were kept as produced and each reproduced its frozen predictions exactly. [Replay receipt](paired-evidence-c29-results.json)

The Sentiment Labelled Sentences benchmark uses the 3,000 sentences released by Kotzias et al. Adult uses the original training archive by Becker and Kohavi, with the published Adult test file outside this comparison. Both are grouped local holdouts. [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) · [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult)


## C33 — Run the complete workflow under Linux isolation

The Manjaro server used the single contract command to prepare data, fit, verify the exported artifacts and grade with held labels. Bubblewrap masked the source CSV and held targets during fit and export verification and put those subprocesses in a separate network namespace. The isolation probes passed. Each completed run resumed with the original receipt bytes and zero additional fits. [Execution receipts and environment](linux-isolation-c33-results.json)

| Registered data and split | Metric | Selected | Control | Fits |
|---|---|---:|---:|---:|
| Electricity, chronological | AUC | 0.85259 | 0.83731 | 9 |
| Spaceship, passenger groups | Accuracy | 0.81011 | 0.79872 | 9 |
| SMS, duplicate message groups | Average precision | 0.98399 | 0.97356 | 9 |
| Diabetes, offline regression demo | RMSE | 53.20424 | 53.20424 | 8 |

Across the original macOS and Linux runs, all three C22 held populations and target values matched. Parquet bytes differed with different writer versions. Electricity and Spaceship retained their held scores. The SMS text recipe's average precision changed by +0.00015 and individual probabilities differed by up to 0.02628. On the same fitting rows, the two 40,000-term character vocabularies shared 36,715 terms. Each platform's 3,285 unique terms appeared exactly three times, at a cutoff shared by 10,461 eligible terms. This identifies a frequency tie at the vocabulary boundary. Exact replay of a saved model was verified on Linux. Exact equivalence of a fresh fit across these environments was not achieved. [C22 reference](sealed-v2-results.json) · [Cross-host audit](linux-isolation-c33-results.json)


## C34 — Break character vocabulary ties deterministically

The candidate keeps the character n-grams, document frequency threshold, 40,000-term cap, TF-IDF and logistic model. It orders equally frequent terms by name. Both hosts used the same six fits on identical prepared files. Independent grading checked held row order after the exported models had reproduced their predictions locally. [Frozen protocol](stable-char-c34.json) · [Cross-host report](stable-char-c34-results.json)

| Fixed held panel | Legacy maximum cross-host probability difference | Stable maximum difference | Stable held metric on both hosts |
|---|---:|---:|---:|
| SMS | 0.02628 | 2.55 × 10⁻¹⁵ | AP 0.98382 |
| Disaster Tweets | 0.02576 | 1.89 × 10⁻¹² | F1 0.74902 |
| Sentiment | 4.23 × 10⁻¹⁵ | 3.55 × 10⁻¹⁵ | F1 0.80857 |

All three stable ordered vocabularies matched. On Sentiment, where 31,101 eligible terms fit under the cap, the held score was identical to the control and probability differences were below 10⁻¹⁵ within each host. The stable candidate scored slightly below the control on the capped SMS and Disaster Tweets panels, with both paired intervals crossing zero on each host. Keep it as an opt-in comparison when portability is an explicit requirement. [Implementation](../../ml_system/recipes.py)


## C35 — One contract for document retrieval

The shared workflow now prepares a frozen lexical candidate pool, screens supervised rerankers on development queries, verifies the export and grades held judgments independently. We compared random, hard and mixed negatives under a four-fit maximum per collection. A reranker had to beat the lexical control on development before it could be refitted and used for the held test. The Linux probe verified denial of the raw qrels, private grading labels and the host network namespace during fit and export verification. [SciFact contract](retrieval-scifact-c35.json) · [FiQA contract](retrieval-fiqa-c35.json) · [Execution receipts](sealed-retrieval-c35-results.json)

| Held collection | Queries | Selected recipe | nDCG@10 | Lexical control | Fits |
|---|---:|---|---:|---:|---:|
| SciFact | 300 | Random negatives | 0.65751 | 0.61567 | 4 |
| FiQA | 648 | Lexical | 0.18511 | 0.18511 | 3 |

SciFact improved by 0.04184, with a paired interval of [0.02165, 0.06250]. All learned rerankers lost to the lexical control on FiQA development queries. In the held FiQA pool, 258 of 648 queries had no relevant candidate. This is a separate, post-hoc check on the candidate stage. Reranking can help the queries for which that stage retrieves relevant documents. [Per-panel development scores, candidate recall and oracle](sealed-retrieval-c35-results.json)

Both runs resumed with the original result bytes and zero additional fits. The shared retrieval code also reproduced all ten ranking hashes and all numerical results from the earlier C16 ablation. The reported scores apply to these registered query splits. [Reproduction commands](README.md#run-a-document-retrieval-contract) · [Previous ablation](../campaign/RESULTS.md#c16--supervised-beir-reranking)


## C36 — Compare candidate quality at the same retrieval depth

Each method returned at most 50 candidates per query. The frozen arms were the previous word/character TF-IDF control, BM25, BGE-small and reciprocal-rank fusion of BM25 and BGE. The two fusion inputs used depth 100 and equal weights. SciFact and FiQA were reused panels. ArguAna tested a distinct retrieval domain. The released checkpoint's pretraining overlap with the benchmarks was not audited. [Protocol](retrieval-candidates-c36.json) · [BGE release](https://huggingface.co/BAAI/bge-small-en-v1.5) · [RRF paper](https://doi.org/10.1145/1571941.1572114)

| Held collection | TF-IDF recall@50 | BM25 | BGE | BM25 + BGE fusion |
|---|---:|---:|---:|---:|
| SciFact, 300 queries | 91.02% | 86.37% | 91.27% | **93.83%** |
| FiQA, 648 queries | 40.28% | 44.45% | 58.55% | **60.82%** |
| ArguAna, 1,406 queries | 92.25% | 87.98% | 96.37% | **97.16%** |

BGE and fusion both passed the gate for a separate workflow comparison. In FiQA, fusion recovered 130 queries that TF-IDF missed and lost six previously covered queries. The number of queries with zero relevant candidates fell from 258 to 134. A post-hoc paired comparison showed that the added candidates did not necessarily improve the first ten positions. BGE alone scored 0.3673 nDCG@10 on FiQA and 0.5797 on ArguAna, both higher than fusion. The paired fusion-minus-BGE intervals were [−0.0482, −0.0116] and [−0.0425, −0.0116]. [Metrics and query-paired comparisons](retrieval-candidates-c36-results.json)

ArguAna's pinned judgments contain five relevant document IDs absent from its pinned corpus. The first grader rejected the mismatch before emitting scores. The grader was corrected to retain all 1,406 queries and count the absent positives as unreachable under every method. All ranked candidates still had to be present in the corpus. [BEIR issue](https://github.com/beir-cellar/beir/issues/172) · [Dataset audit](https://huggingface.co/datasets/Hyukkyu/beir-arguana)

The full rankings took 101.2 and 97.3 seconds on the same RTX 4080 SUPER system and reproduced the prediction SHA256 and all scores. FiQA's dense index construction took 35.9 seconds in the first run, while BM25 index construction took 1.7 seconds. A separate grader accessed held labels after ranking was committed. The repeated ranking process passed all thirteen held-file denials and used a separate network namespace. The completed experiment measures fixed candidate depth and first-stage cost. [Reproduction commands](README.md#compare-sparse-and-dense-retrieval-candidate-pools)

## C37 — Compare complete retrieval workflows at fixed depth

C37 replaced the candidate source while keeping the C35 split, feature representation, reranker recipes and four-fit ceiling for each provider. The candidate stage exported rankings for the complete public query banks of SciFact and FiQA. The Linux probe verified a separate network namespace and denied 18 known held-label aliases during this stage. A second isolated generation denied 24 aliases and reproduced all four shortlist files byte for byte. The TF-IDF rankings and model hashes matched the published C35 control in both collections. All six workflows used identical query splits and target bytes within each collection. Each export reproduced both selected and untreated rankings exactly and resumed with unchanged receipts. [Protocol](retrieval-workflow-c37.json) · [Run and comparison receipts](retrieval-workflow-c37-results.json)

| Collection | Candidate source | Recall@50 | Candidate-order nDCG@10 | Selected nDCG@10 | Paired 95% delta vs selected TF-IDF |
|---|---|---:|---:|---:|---:|
| SciFact | Word + character TF-IDF | 0.9102 | 0.6157 | 0.6575 | — |
| SciFact | BGE | 0.9127 | 0.6965 | 0.6965 | −0.0009 to +0.0792 |
| SciFact | BM25 + BGE fusion | 0.9383 | 0.7041 | 0.7041 | +0.0161 to +0.0773 |
| FiQA | Word + character TF-IDF | 0.4028 | 0.1851 | 0.1851 | — |
| FiQA | BGE | 0.5855 | 0.3673 | 0.3673 | +0.1547 to +0.2098 |
| FiQA | BM25 + BGE fusion | 0.6082 | 0.3372 | 0.3372 | +0.1307 to +0.1730 |

Fusion passed the predeclared promotion gate for an independent evaluation. BGE was stronger on the FiQA first page, while its SciFact interval included zero relative to the selected TF-IDF workflow. For all four dense and fused panels, development retained the source order. The current rerankers use lexical similarity, token coverage and document length. The results locate the gain in retrieval and motivate testing a scorer that can use semantic or candidate-source features. They do not measure other reranker families. Candidate generation took 90.8 seconds on one RTX 4080 SUPER across both collections, including both index builds. These BEIR splits informed earlier work, and the released BGE checkpoint's training overlap is unverified.

## C47 — Freeze the research inputs before fitting

C47 ran the paired-evidence workflow on frozen Seoul Bike forecasting and UCI Sentiment panels. The interrupted trial stopped after registration, discarded its external index and resumed with the stored catalogue and SQLite snapshot. On both tasks, it reproduced the complete research receipt, selected recipes, development splits and both held prediction tables. Each arm used nine fits out of ten. The registered comparison is about repeatability on previously studied panels.

The scope audit compared six cards linked to five competitions through ranked writeups, papers or prior experiments. The previous paper-only lookup exposed all six after excluding the competition links. The current general, paper and SQLite searches withhold the affected entries from the blind profile. The same cards remain visible under an open profile. [Protocol](../campaign/tasks/evidence-snapshot-c47.json) · [Measured receipt](../campaign/reports/evidence-snapshot-c47.json)
