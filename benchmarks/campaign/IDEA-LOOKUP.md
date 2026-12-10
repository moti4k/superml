# Find an experiment by task and data capabilities

The source index locates patterns in code. The curated catalog connects mechanisms to their data prerequisites, verification experiments and pinned author evidence. The lookup works offline from a checkout.

```bash
python -m ml_system.campaign.ideas \
  --text 'Forecast store demand with promotion schedules and recent sales history' \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 3
```

The lookup returns ideas in three groups. `ready` means the task profile states that the prerequisites hold. `needs_data` identifies an open question about the inputs. `incompatible` records a requirement contradicted by the profile. Each result includes matching terms, matching capabilities, provenance and an experiment proposal. With an empty brief, the lookup can use declared data capabilities alone. Choose capability names from the [catalog](idea-cards.json).

Pass `--profile` with a JSON object containing `description`, `available` and `unavailable`. In a sealed training contract, use `research.description`, `research.traits` and `research.unavailable`. The sealed run adds the catalog digest and recommendations to `search/research.json`. The learner continues to use the registered search budget, so observed model changes can be tested independently. Availability that depends on the real deployment clock, licenses or data joins must be established separately from the column names.

The catalog has 15 manually reviewed hypotheses across M5, Eedi, NFL and ARC. A linked node records its source, upstream dependencies and verified competition placement. An author result provides an existence example. The controlled protocol and local transfer results determine how much to trust it on a new problem.

## First check of retrieval

Eight authored task briefs were evaluated twice with identical wording and one changed data capability. The relevance judgments and excluded ideas were fixed before scoring. The same text matcher was used in both modes.

| Method | Mean nDCG@3, 14 profiles with a relevant idea | Incompatible ideas among the first three recommendations | Abstentions on two profiles with no viable catalog entry |
|---|---:|---:|---:|
| Text similarity | 0.747 | 12 | 0/2 |
| Text similarity with data requirements | 0.945 | 0 | 2/2 |

The benchmark is a contract stress test with hand-authored queries. It deliberately contains contradicted data assumptions. When all requirements hold, ordering still depends on lexical overlap. The query about student misconceptions ranked hard negatives ahead of the query construction mechanic. A held-out panel written by independent reviewers and equal-budget model searches can measure whether the ranking proposes better experiments faster. [Probe registration](tasks/idea-lookup-probes.json) · [Per-profile results](reports/idea-lookup-probes-20261210.json)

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
