# Find an experiment by task and data capabilities

The source index locates patterns in code. The curated catalog connects mechanisms to their data prerequisites, verification experiments and pinned author evidence. The lookup works offline from a checkout.

```bash
python -m ml_system.campaign.ideas \
  --text 'Forecast store demand with promotion schedules and recent sales history' \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 3
```

The lookup returns ideas in three groups. `ready` means the task profile states that the prerequisites hold. `needs_data` identifies an open question about the inputs. `incompatible` records a requirement contradicted by the profile. Each result includes matching terms, matching capabilities, provenance and an experiment proposal. With an empty brief, the lookup can use declared data capabilities alone. Choose capability names from the [catalog](idea-cards.json).

Pass `--profile` with a JSON object containing `description`, `available` and `unavailable`. In a sealed training contract, use `research.description`, `research.traits` and `research.unavailable`. The sealed run adds the catalog digest and recommendations to `search/research.json`. The default policies use the lookup as supporting evidence. The experimental `evidence` policy can offer one compatible recipe from a ready card within the same fit budget. Availability that depends on the real deployment clock, licenses or data joins must be established separately from the column names.

The catalog has 47 manually reviewed hypotheses. Sources include M5, Eedi, NFL, ARC and primary research on text representation, category encoding, video change detection and ordered measurement windows. A linked competition node records its source, upstream dependencies and verified placement. An author result provides an existence example. The controlled protocol and local transfer results determine how much to trust it on a new problem.

## First check of retrieval

Eight authored task briefs were evaluated twice with identical wording and one changed data capability. The relevance judgments and excluded ideas were fixed before scoring. The same text matcher was used in both modes.

| Method | Mean nDCG@3, 14 profiles with a relevant idea | Incompatible ideas among the first three recommendations | Abstentions on two profiles with no viable catalog entry |
|---|---:|---:|---:|
| Text similarity | 0.747 | 12 | 0/2 |
| Text similarity with data requirements | 0.945 | 0 | 2/2 |

This benchmark used the original 15-card snapshot and hand-authored queries. It deliberately contains contradicted data assumptions. When all requirements hold, ordering still depends on lexical overlap. The query about student misconceptions ranked hard negatives ahead of the query construction mechanic. A held-out panel written by independent reviewers and equal-budget model searches can measure whether the ranking proposes better experiments faster. [Probe registration](tasks/idea-lookup-probes.json) · [Per-profile results](reports/idea-lookup-probes-20261210.json)

## First transfer from the new cards

C21 follows the M5 calendar idea on UCI Bike Sharing and controls for the learner and historical features. Both models predict a week at a time using only observed count lags of 168 hours or longer. The calendar branch adds the published holiday flag, working day and month. There are 2,181 evaluated hours at 13 rolling origins. The model uses no observed weather from the forecast horizon.

| Recipe | Overall MAE ↓ | Holiday MAE ↓ | Other hours MAE ↓ |
|---|---:|---:|---:|
| Fixed direct model with standard time and lag features | 61.28 | 62.06 | 61.26 |
| Same recipe with calendar fields | 60.93 | 31.14 | 61.59 |

The paired interval for calendar minus control MAE is **−2.23 to +1.31**. The predeclared confirmation criterion requires the upper bound below zero. The holiday panel contains just 47 hours. The result supports investigating holiday-specific gains on additional dates. [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset) · [Frozen contract](tasks/bike-calendar-c21.json) · [Result and per-origin scores](reports/bike-calendar-c21-20261210.json)

```bash
python -m ml_system.campaign.calendar_trial \
  benchmarks/campaign/tasks/bike-calendar-c21.json /path/to/bike-sharing.zip
```

## Let an applicable idea enter the model search

Use `"policy": "evidence"` inside the sealed contract's `search` object together with `research.description`. This policy starts with the guided shortlist. It preserves the first control and may replace the final exploratory slot with a distinct locally implemented recipe. The idea must be marked ready based on the stated capabilities. The recipe must be compatible with the task's model bank. If the destination competition is the card's only evidence source, the card is excluded before ranking.

A calendar recipe requires declared future availability and declared calendar features. Category pooling requires an observed base feature with at least 32 categories. Mixed word and character features require a text task and a declared short-text variation context. The search plan records the card, replacement, catalog hash and adaptation. [C23 protocol](../system/evidence-vs-guided-20261210.json)

C23 changed ten shortlists out of twelve and recorded four credible losses. The evidence policy remains experimental. The affected cards link to the recipe-specific outcomes. [C23 results](../system/RESULTS.md#c23--one-executable-idea-at-a-fixed-screening-budget)

C28 changed one calendar representation at a time. Pairing hour with working-day status improved the same Ridge model on three chronological panels. The measured candidate remains cheaper to fit than the tree with the cyclic calendar, which had lower error on the I-94 panel. The catalog proposes the interaction when the forecast is hourly and the working-day calendar is available at prediction time. [C28 results](../system/RESULTS.md#c28--isolate-calendar-representation-from-learner-choice)

The experimental `paired_evidence` policy keeps the guided prefix and considers a distinct final candidate only if its same-learner control is already in that prefix. This permits testing the hourly profile alongside raw Ridge and the guided tree, the weighted text representation alongside its character parent, or category count encoding alongside the original linear classifier. An eligible card offers an experiment without changing the existing finalist rule. [C29 protocol](../system/paired-evidence-c29.json)

C29 reproduced the earlier guided predictions on the two original forecast panels. On the separate Seoul panel, selection shifted from a blend to the hourly linear recipe and the held point estimate declined. Every paired interval across the broader comparison included zero. The protected slot stays opt-in. [C29 results](../system/RESULTS.md#c29--keep-the-guided-challengers-when-screening-a-matched-idea)

For static-camera motion detection, the catalog offers comparing brightness correction and connected foreground shape against a raw reference. It requires a static view and an available unlabeled reference prefix. The card records the large gains in simulation, the loss from brightness correction alone on real videos, and the inconsistent transfer of the combined method across scenes. It proposes a paired experiment and has no automatic training recipe. [C25–C26 results](RESULTS.md#c25-and-c26--from-rendered-occupancy-to-real-video-motion)

For numeric measurement windows with verified bin coordinates, the catalog proposes testing symmetric region summaries with paired linear and nonlinear controls. The external E047 test found a gain for boosting, with lower AUC on eight of 22 chromosomes, and a linear contrast centered near zero. [C30 results](RESULTS.md#c30--expression-windows-on-held-chromosomes)


The RSNA audit adds training-only auxiliary teachers, region-restricted pooling, separate target validity masks and validated inference fallback. A teacher idea becomes ready when both an extra fit-time modality and an independent expert panel are declared. The region idea needs an inference-available region proposal. The mask idea needs credible target mapping across sources. The fallback idea requires a valid base model and a fixed output contract. These entries propose controlled experiments. C31 measured global slice pooling and adjacent slices on one public MRI series. [RSNA graphs and findings](RESULTS.md#ranked-rsna-approaches)

The Optiver audits added cards for a past-only target scale, a capacity-matched finite-difference branch and contemporaneous peer context. The cards describe prerequisites and comparisons. The linked author results establish where a technique appeared. Transfer remains to be measured. [Optiver graphs](OPTIVER-SOLUTION-GRAPHS.md)

The Airline audit links class-conditional scoring and aligned stacking to the winning code. The C41 inexpensive likelihood implementation adds one parent per field. Its blend regressed on both exposed Airline splits and did not show a reliable gain in both repeats on any confirmation family. The measured result does not enable a search slot. [C41 trial](RESULTS.md#c41--test-class-conditional-likelihood-as-an-alternative-ensemble-member)

C42 adds a binary OOF logit-stack policy to the sealed workflow. A task contract pins compatible members, fold identities and the total fit budget. The audit quantifies gains against two fixed means, checks the strongest OOF-selected single member separately, and records the chronological reversal. The promotion rule stays closed. [C42 evidence](RESULTS.md#c42--evaluate-oof-logit-stacking-against-two-fixed-means)

## Find and audit scientific papers

The [paper catalog](research-papers.json) has 27 analyses. Each entry identifies the source version and section or table, describes the authors' control and data, and separates the reported result from limitations. When a PDF was downloaded, the entry pins the exact copy and its SHA256. The idea links state the capabilities needed to apply the mechanism and propose a local test. Some ideas link both papers and ranked competition code.

```bash
python -m ml_system.campaign.ideas --source paper \
  --text 'calibrate heteroscedastic regression prediction intervals' \
  --available supervised-regression --available calibration-set

python -m ml_system.campaign.ideas --source competition \
  --text 'reconcile hierarchy and aggregate sales forecasts' \
  --available multi-step-forecast --available hierarchy-membership
```

The first lookup marks exchangeability as an open assumption. Explicitly unavailable capabilities make a related idea incompatible. New sealed runs add `paper_lookup` to `search/research.json`. The catalog digest includes the resolved analyses. The workflow loads these files locally at planning time and stores the result for replay. Paper claims do not create executable training recipes.

To extend coverage, search the public Crossref metadata with a short, explicit query. Only these search terms go to the provider. The response supplies bibliographic leads. Read the primary paper, check its study type and comparator, and then add the versioned analysis and a linked transfer experiment to the catalog. Crossref's DOI-based coverage omits some conference papers and preprints, so use primary proceedings and arXiv where appropriate. [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)

```bash
python -m ml_system.campaign.literature 'retrieval late interaction token embeddings' --limit 8
```

### Conflicting results become experiments

DLinear compared direct linear forecasters against earlier attention baselines. PatchTST reported a gain from patching within a fixed lookback on Traffic. The catalog pairs these sources and asks for identical lookback, horizon and normalization. The original RevIN study and a later preprint motivate separate tests of per-window scale, trainable affine parameters and the training loss scale. [DLinear](https://arxiv.org/abs/2205.13504v3) · [PatchTST](https://arxiv.org/abs/2211.14730v2) · [RevIN](https://openreview.net/pdf?id=cGDAkQo1C0p) · [Normalization ablation](https://arxiv.org/abs/2603.11869v1)

The MLE-agent entries link targeted block refinement, diagnostic reasoning, experiment memory and session handoff to separate matched-budget tests. The Spooky pilot uses another catalog hypothesis, supervised n-gram log ratios. Its held log losses were above the medal cutoff for all three seeds. [Protocol and actual scores](MLE-BENCH.md)
