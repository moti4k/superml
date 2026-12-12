# Kaggriculture ranked methods and controlled local replay

The frozen anonymous plan proposed a liquidity-aware controller, causal prices and shallow planning. C15 tested price estimation, C20 improved worker dispatch and C60 extends the latter with a controlled crop-menu comparison. Published top solutions used longer-horizon strategies obtained through replay imitation, search-generated teachers, self-play or some combination. The reference reports describe those approaches. They do not put SuperML on the final rating table. [Blind plan](receipts/case-104.json) · [Final competition procedure](https://www.kaggle.com/competitions/kaggriculture/overview/frequently-asked-questions) · [Source and placement receipt](reports/kaggriculture-ranked-methods-c60.json)

| Place | Useful distinction |
| --- | --- |
| 1 | Alternate replay imitation with terminal self-play. Generate demonstrations for operations that the policy rarely discovers, such as a late crop or an extra quadrant. |
| 2 | Keep a stateful order overlay above a replay-derived controller. The author reports substantial matchup-specific gains against the winner from its wheat overlay. |
| 4 | Extract what the engine accepted instead of training directly on requested quantities. The reported gain also includes a feeding rule. |
| 6 | Preserve the first 11 days and train PPO on cached later trajectories. Keep the action history across the deployment switch. |
| 7 | Train on recent teacher versions, predict future task and destination before emitting atomic moves, and protect goods before settlement. |

Two follow-up questions are registered. First compare executed and raw replay labels on identical replay groups and score closed-loop play. Then test function-preserving growth with separate accounting for parent and continuation compute. The Net2Net paper establishes an acceleration on its Inception experiments and leaves the self-play setting open. [Idea cards](idea-cards.json) · [Net2Net](https://arxiv.org/abs/1511.05641)

## C60, controlled dispatch and crop menu

The four policies share the C20 15-plant cap, two daily hires, task priorities, cash reserve and price formula. The joint arm optimizes the sum of those same job scores over distinct workers and tiles. It introduces no extra simulated lookahead. Both menus use the same pricing logic. The expanded menu adds tomato and strawberry.

The development phase ran 192 games and selected the joint five-crop policy by win-equivalent followed by bank margin. The confirmation phase ran 384 games on 12 new seeds with both seats and four different opponent policies. The six-file interpreter bundle from the last published Kaggriculture engine change is byte-identical to C20's pinned copy. [Registration](tasks/kaggriculture-dispatch-c60.json) · [Kaggle engine change](https://github.com/Kaggle/kaggle-environments/commit/28b6d8af3ce73926b3d0fda1410c1ddd8384ab8c) · [Replay and paired results](reports/kaggriculture-dispatch-c60.json)

| Dispatch | Crop menu | Wins / draws / losses | Win-equivalents | Mean bank margin |
| --- | --- | ---: | ---: | ---: |
| Greedy | Three | 48 / 0 / 48 | 50.00% | +5,645 |
| Joint | Three | 48 / 0 / 48 | 50.00% | +5,744 |
| Greedy | Five | 70 / 0 / 26 | 72.92% | +9,608 |
| Joint | Five | 70 / 0 / 26 | 72.92% | +9,666 |

Expanding the menu added **22.92 points** under both dispatch rules. The seed-paired 95% interval was **+18.75 to +25.00 points** in both comparisons. Joint assignment improved the bank margin by **+98** with three crops and **+58** with five crops, with no change in match outcomes. Against the flexible four-unit rival that also had access to the full menu and joint assignment, the selected policy still lost all 24 games. The selected policy passed the preregistered gate against the three-crop control in this local league.

Independent retraining-free replay checked all 576 match outcomes, actions, terminal banks and operation counts. The replay used the same inputs and a different output directory with networking denied. Eight pre-existing C20 match traces also reproduced with the legacy controller settings. The host scoring population was unavailable and the local suite contains no participant policies. [Development trace](reports/kaggriculture-dispatch-c60-development.jsonl.gz) · [Confirmation trace](reports/kaggriculture-dispatch-c60-confirmation.jsonl.gz)

```bash
python -m ml_system.campaign.farm_dispatch /path/to/engine-cache \
  benchmarks/campaign/tasks/kaggriculture-dispatch-c60.json /path/to/new-run
python -m ml_system.campaign.cohort_review \
  benchmarks/campaign/cohort-status-20261210.json \
  benchmarks/campaign/cohort-submission-deadline-receipts.json
```

## Documented pipelines

### Rank 1, M & M & P & Q

```mermaid
flowchart LR
    n1["1. Target uncovered strategies using replay analysis and a search-based teacher with per-tile dynamic programming"]
    n2["2. Use a vectorized Rust port of the official simulator to collect games"]
    n3["3. Encode both farms and estimate unavailable opponent inventories before decoding actions"]
    n4["4. Imitate selected public and heuristic replays to introduce missing strategies"]
    n5["5. Use function-preserving growth as a tool for continuing training"]
    n6["6. Resume win-loss self-play after imitation and use its failures to choose the next replay curriculum"]
    n1 --> n4
    n3 --> n4
    n4 --> n5
    n2 --> n6
    n5 --> n6
```

Sources in node order. [1](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#60), [2](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#58), [3](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#58), [4](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#59), [5](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#58), [6](https://d1eu30co0ohy4w.cloudfront.net/pfn/20261127_kaggler_open_house_pfn#59)

### Rank 2, Victor

```mermaid
flowchart LR
    n1["1. Encode public tiles and units and decode market and worker commands sequentially"]
    n2["2. Fit team-conditioned replay imitation and fine-tune toward a strong teacher"]
    n3["3. The published reproduction uses older checkpoints and reuses a fraction of losses in PPO"]
    n4["4. Apply a stateful wheat order overlay with a budget and order-slot checks"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [2](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [3](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [4](https://github.com/vmerckle/kaggriculture/blob/bd74cfa32e0a364467e1601b415061375e6427a8/rules.py#L285-L309)

### Rank 4, Farmcore

```mermaid
flowchart LR
    n1["1. Replay game transitions to derive action labels that the engine actually executed"]
    n2["2. Fit a one-pass action transformer by behavior cloning"]
    n3["3. Attach a feeding rule to the imitated policy in the final submission"]
    n1 --> n2
    n2 --> n3
```

Sources in node order. [1](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [2](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [3](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t)

### Rank 6, Dieter, CroDoc, Eduardo Rocha de Andrade

```mermaid
flowchart LR
    n1["1. Use a fixed reference action tape alongside current observations and short action history"]
    n2["2. Clone selected public policies and freeze the opening behavior"]
    n3["3. Cache day-12 opening terminal states and action histories for collecting late rollouts"]
    n4["4. Optimize the late policy against a league with final game outcome and bounded bank-margin reward"]
    n5["5. Switch from the frozen opening to the late policy while retaining the four-turn history"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n2 --> n5
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up), [2](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up), [3](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up), [4](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up), [5](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up)

### Rank 7, DECEM

```mermaid
flowchart LR
    n1["1. Cap sale labels against stock after applying unit moves and derive realized animal purchases"]
    n2["2. Train on recency-weighted replays with team, version and outcome conditioning and specialize on recent versions"]
    n3["3. Condition unit commands on earlier units and on multiple possible task and tile targets"]
    n4["4. Liquidate predicted shed overflow and return carried goods before terminal settlement"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://github.com/Decem-Y/kaggriculture-bc/blob/aee439423f1d714ae4a0e24487900883ead04e3f/src/labels.py#L107-L132), [2](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t), [3](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t), [4](https://github.com/Decem-Y/kaggriculture-bc/blob/aee439423f1d714ae4a0e24487900883ead04e3f/src/policy.py#L296-L382)
