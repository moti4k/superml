# Optiver solution graphs

The four audits cover two different forecasting tasks. The diagrams mark author descriptions and pinned code separately. The period-by-period official rankings govern placement when the discussion title reflects an earlier snapshot.

## Realized Volatility Prediction

The final private leaderboard places nyanp first and [PKSHA]life is volatile fourth. PKSHA's title was written when the team was provisionally third. Both accounts discuss nearest-neighbor market features. The more actionable independent comparisons are causal neighbor features versus plain window aggregates, then local target rescaling with the same learner and metric. [Final leaderboard](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/leaderboard)

The linked nyanp repository includes research-stage code. Its clustering notebook also has centered rolling windows, so the complete notebook cannot serve as a causal streaming template. Neighbor construction on an entire unlabeled evaluation batch is a separate assumption from fitting against past-only features. [Clustering notebook at the audited revision](https://github.com/nyanp/optiver-realized-volatility-prediction/blob/c06e933fba50e1821f3b1fe59f8df70c6e2415c3/notebook/lightgbm-clustering-model.ipynb)

### 1-е место, nyanp

```mermaid
flowchart LR
    n1["1. Масштабы прошлого окна по стакану и сделкам"]
    n2["2. Агрегации по похожим инструментам и интервалам"]
    n3["3. Хронологическая проверка восстановленного порядка"]
    n4["4. LightGBM, MLP и CNN на агрегатах"]
    n5["5. Объектив обучения с относительной ошибкой"]
    n6["6. Смешивание моделей по проверочным прогнозам"]
    n1 --> n2
    n1 --> n4
    n2 --> n4
    n4 --> n6
    n3 --> n6
    n5 --> n6
```

Источники по порядку узлов. [1](https://github.com/nyanp/optiver-realized-volatility-prediction/blob/c06e933fba50e1821f3b1fe59f8df70c6e2415c3/notebook/lightgbm-clustering-model.ipynb) (ячейка 6, строка 33), [2](https://github.com/nyanp/optiver-realized-volatility-prediction/blob/c06e933fba50e1821f3b1fe59f8df70c6e2415c3/notebook/lightgbm-clustering-model.ipynb) (ячейка 9, строка 25), [3](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors), [4](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors), [5](https://github.com/nyanp/optiver-realized-volatility-prediction/blob/c06e933fba50e1821f3b1fe59f8df70c6e2415c3/src/nn.py#L165), [6](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors)

### 4-е место, [PKSHA]life is volatile

```mermaid
flowchart LR
    n1["1. Сходные состояния рынка и относительные расстояния"]
    n2["2. Цель в единицах наблюдаемой волатильности"]
    n3["3. Вспомогательный прогноз из половин наблюдаемого окна"]
    n4["4. LightGBM и полносвязные сети"]
    n5["5. Стэкинг и возврат масштаба прогноза"]
    n1 --> n4
    n2 --> n4
    n3 --> n4
    n4 --> n5
    n2 --> n5
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio), [2](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio), [3](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio), [4](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio), [5](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio)

## Trading at the Close

hyd's terminal model covers two different axes, time within a stock and simultaneous stocks, with a tree on shared inputs. Shahbazi's published notebook shows separate raw, difference and time streams with residual convolutions, a different feature path for the tree, and updates after the API releases prior targets. The latter is a property of the API contract. [Competition and scoring protocol](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview) · [hyd's report](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) · [Shahbazi's report](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486169)

The published reports do not isolate the cause of the final score. The source also distinguishes a timed-out fifth update from the run that completed four updates. For transfer, preregister a prediction-cutoff check, a capacity-matched finite-difference ablation, and a separate peer-context comparison. Use delayed feedback only with an explicit authorized release clock. For a callback that serves each anonymous sequence independently, the temporal comparison remains applicable. [Idea lookup](IDEA-LOOKUP.md)

### 1-е место, hyd

```mermaid
flowchart LR
    n1["1. Последние 81 торговый день для проверки"]
    n2["2. Позиция в фазе аукциона и признаки среза рынка"]
    n3["3. Отбор 300 признаков по важности CatBoost"]
    n4["4. GRU по временным отсчётам одной бумаги"]
    n5["5. Transformer по бумагам того же момента"]
    n6["6. CatBoost на общем наборе признаков"]
    n7["7. Обновление на уже раскрытых целях"]
    n8["8. Веса трёх моделей подобраны на той же проверке"]
    n9["9. Вычитание взвешенного среднего среза"]
    n2 --> n3
    n3 --> n4
    n3 --> n5
    n3 --> n6
    n4 --> n7
    n5 --> n7
    n6 --> n7
    n4 --> n8
    n5 --> n8
    n6 --> n8
    n1 --> n8
    n7 --> n8
    n8 --> n9
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [2](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [3](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [4](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [5](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [6](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [7](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [8](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), [9](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution)

### 7-е место, Nima Shahbazi

```mermaid
flowchart LR
    n1["1. Окно наблюдений по инструменту и дню"]
    n2["2. Параллельные разности по нескольким лагам"]
    n3["3. Остаточные свёртки над значениями, временем и разностями"]
    n4["4. LightGBM с отдельными признаками"]
    n5["5. История целей после раскрытия платформой"]
    n6["6. Обновление деревьев и нейросетей по доступным меткам"]
    n7["7. Взвешивание табличных и нейронных прогнозов"]
    n1 --> n2
    n1 --> n3
    n2 --> n3
    n3 --> n6
    n4 --> n6
    n5 --> n6
    n3 --> n7
    n4 --> n7
    n6 --> n7
```

Источники по порядку узлов. [1](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 10, строка 62), [2](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 11, строка 43), [3](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 11, строка 67), [4](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 20, строка 130), [5](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 20, строка 122), [6](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 20, строка 131), [7](https://github.com/nimashahbazi/optiver-trading-close/blob/d34dd84fc43c62ed4c172c4f648582103b5ad596/inference/optiver-258-final-mm%205_4300.ipynb) (ячейка 20, строка 218)

## Matched transfer tests

| Mechanism | Closest comparison | Required evidence before use |
|---|---|---|
| Forecast relative to recent scale | Raw target with the same scale feature, then normalized target with the same learner | Scale exists at the prediction cutoff. Score after inverting the target transform. Include the low-scale regime. |
| Separate finite-difference stream | Raw-window CNN with matched parameter count and identical lookback | Exact prefix and reset behavior. Compare width and compute separately from the added representation. |
| Context across entities | History-only model, observed-peer aggregates, then an encoder on the same peers | The production callback actually supplies aligned peers. Replay partial and delayed arrivals. |
| Updating on delayed labels | Frozen model with and without the update policy under the same time budget | Training labels are explicitly released before each update. Replay the release schedule and count inference cost. |

These comparisons are registered as ideas. The ranked sources establish which mechanisms were present. They leave the increments from individual mechanisms open.
