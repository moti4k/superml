# Ranked pipelines for speech, flood mapping and polygon packing

C50 expands the reviewed corpus by 22 ranked solutions in eight evaluation scopes. Seven of the scopes are new to the graph index. A track has its own scope when its organizers ran a separate ranking with its own inputs and metric. The source catalogue preserves each rank, step, dependency and code or report anchor. The cross-domain examples below show how to read the graphs and which comparisons they motivate.

| Contest or track | Ranks reviewed in C50 | Main comparison to register |
| --- | --- | --- |
| Kaggle Airline Satisfaction | 9, alongside the existing rank 1 | Tabular reconstruction alone versus reconstruction plus replacement detection |
| On Top of Pasketti, word | 1–3 | WER-based filtering and weight averaging under a held-speaker protocol |
| On Top of Pasketti, phonetic | 1–3 | Grouped candidate reranking versus edit-risk decoding and full-string voting |
| Lost in Transcription, Spanish–English | 1–2 | Edit-distance pivot and word votes versus a confusion network on the same members |
| Lost in Transcription, Spanish–Nahuatl | 1–2 | Dialect routing and spelling normalization with paired evaluation per variety |
| Lost in Transcription, Indonesian–Javanese | 1–2 | Diverse decoding ensemble versus one adapted, weight-averaged model at measured runtime |
| STAC Overflow | 1–3 | Maximum versus mean fusion of fixed masks across held flood events |
| Kaggle Santa 2025 | 1–4, 8–9 | Periodic and quasi-random starts, exact feasibility, and region replacement at equal cost |

### Speech

Both Lost in Transcription runners-up in Spanish–English and Spanish–Nahuatl use word alignment. Spanish–English places a weighted confusion network after an initial vote. Spanish–Nahuatl can compare voters and the voted transcript under word edit risk. Pasketti phonetic rank 3 votes on complete IPA strings and uses the best individual score to break ties. Rank 1 of the same track fits a tree reranker on grouped N-best candidates. Those operations offer separate ablations with the same candidate roster. [Lost in Transcription placements](organizer-ranked-speech-and-flood.json) · [Spanish–English fusion implementation](https://github.com/drivendataorg/lost-in-transcription-winners/blob/ea79c4cbd6cfa575d6cb45057a2db1126355ffec/sp-en/2nd%20Place/submission/main.py#L86-L135) · [Spanish–Nahuatl output selection](https://github.com/drivendataorg/lost-in-transcription-winners/blob/ea79c4cbd6cfa575d6cb45057a2db1126355ffec/sp-nh/2nd%20Place/submission/asr.py#L198-L215) · [Pasketti whole-string vote](https://github.com/drivendataorg/on-top-of-pasketti/blob/932b3876f15889a69c11a2ff4f1f9d50105317a1/phonetic-track/3rd%20Place/submission/main.py#L102-L123)

```mermaid
flowchart LR
    A["Fixed hypotheses per recording"] --> B["Medoid pivot"]
    B --> C["Weighted confusion network"]
    A --> D["Edit-distance vote"]
    D --> E["Minimum expected edit-risk selection"]
    A --> F["Whole-string majority and score tie-break"]
    A --> G["Learned N-best ranking with fit-excluded candidates"]
```

### Segmentation

STAC rank 1 forms separate mean predictions for CatBoost and two U-Net branches, takes the per-pixel maximum and thresholds at 0.5. Rank 2 averages three U-Nets trained on different splits. Rank 3 includes a different selection of training chips, U-Net++ and fold averaging. To isolate the fusion operator, use the same predicted maps, fit each threshold on identical inner events and score on entirely held events. [Rank 1 fusion code](https://github.com/drivendataorg/stac-overflow/blob/481c80ccb6dcb7c960a1d043e094e35fabadc58c/1st_Place/main.py#L88-L109) · [Rank 2 mean](https://github.com/drivendataorg/stac-overflow/blob/481c80ccb6dcb7c960a1d043e094e35fabadc58c/2nd_Place/src/models/main.py#L71-L81) · [Organizer comparison](https://drivendata.co/blog/stac-overflow-winners)

### Packing

The winner's released code filters mate choices to preserve population diversity and uses batched geometric relaxation. The third-place team builds seeds by recursively composing rectangles, then refines after warm-starting Sparrow. Rank 9 proposes a precomputed collision-severity kernel and anchor-local motifs. Test changes with identical initial layouts or solver budgets, using an independent exact verifier. [Rank 1 code](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/core/pack_ga3.py#L491-L536) · [Rank 3 author write-up](https://khavo.ai/kaggle/2026/02/04/santa25.html) · [Rank 9 author write-up](https://www.kaggle.com/competitions/santa-2025/writeups/exploiting-homogeneity-in-feasibility-driven-polyg)

```mermaid
flowchart LR
    A["Periodic seeds"] --> B["Population crossover"] --> C["Batched relaxation"]
    D["Rectangle library"] --> E["Sparrow warm start"] --> F["Annealing and compression"]
    G["Sobol centers with spacing filter"] --> H["Collision-guided separation"]
    I["Anchor-local motifs"] --> H
    J["Precomputed polygon projection severity"] --> H
    C --> V["Independent feasibility and objective"]
    F --> V
    H --> V
```

The SQLite commands expose the full traced dependencies and evidence type for each entry. Code nodes include source bytes SHA256 where inspected. Author-report nodes cover methods described by the team for which exact implementation anchors were unavailable. Independent evidence applies to the specific controlled experiment named in the method card.

```bash
python -m ml_system.campaign.research_index pipeline lost-in-transcription-sp-nh 2
python -m ml_system.campaign.research_index pipeline santa-2025 9
python -m ml_system.campaign.research_index gaps santa-2025
```

[Graph records](speech-segmentation-packing-ranked-graphs.json) · [Primary organizer standings](organizer-ranked-speech-and-flood.json) · [Airline solution comparison](AIRLINE-SOLUTION-GRAPH.md)
