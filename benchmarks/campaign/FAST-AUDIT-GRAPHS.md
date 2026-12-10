# Графы подходов

## eedi-mining-misconceptions-in-mathematics

### План SuperML

```mermaid
flowchart LR
    n1["1. Вопрос, правильный вариант и выбранный дистрактор"]
    n2["2. Валидация целыми вопросами и группами дубликатов"]
    n3["3. Раздельная оценка меток по доступности примеров"]
    n4["4. Поиск по словам и символам в каталоге и обучающих примерах"]
    n5["5. Семантический поиск по каталогу как контролируемое дополнение"]
    n6["6. Слияние рангов каталога и примеров"]
    n7["7. Априорная частота меток по предмету и навыку"]
    n8["8. Логистический скорер по отдельным сходствам"]
    n9["9. MAP@25 и ограничение списка"]
    n2 --> n3
    n1 --> n4
    n2 --> n4
    n1 --> n5
    n2 --> n5
    n4 --> n6
    n6 --> n7
    n2 --> n7
    n6 --> n8
    n1 --> n8
    n2 --> n8
    n8 --> n9
    n3 --> n9
```

Источники по порядку узлов. [1](receipts/case-201.json#/plan/baseline), [2](receipts/case-201.json#/plan/validation), [3](receipts/case-201.json#/plan/validation), [4](receipts/case-201.json#/plan/baseline), [5](receipts/case-201.json#/plan/hypotheses/2), [6](receipts/case-201.json#/plan/baseline), [7](receipts/case-201.json#/plan/hypotheses/1), [8](receipts/case-201.json#/plan/hypotheses/3), [9](receipts/case-201.json#/plan/metric_implementation_check)

### 1-е место, MTH 101

```mermaid
flowchart LR
    n1["1. Вопрос, правильный вариант и дистрактор"]
    n2["2. Синтетические вопросы и привязка дистракторов к ошибкам"]
    n3["3. Обучение на найденных сложных отрицательных примерах"]
    n4["4. Контрастивное обучение и дистилляция bi-encoder"]
    n5["5. Кандидаты из семантического индекса"]
    n6["6. Текст рассуждения отдельным входом модели"]
    n7["7. Отдельная оценка каждой ошибки"]
    n8["8. Ранжирование списка с мягкими оценками учителя"]
    n2 --> n4
    n3 --> n4
    n4 --> n5
    n1 --> n6
    n1 --> n7
    n6 --> n7
    n5 --> n7
    n7 --> n8
```

Источники по порядку узлов. [1](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/ranker_pointwise/ranker_dataset.py#L59-L77), [2](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/synthetic/generate_claude.py#L218-L226), [3](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/train_llm_embedding.py#L293-L312), [4](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/llm_embedding/eedi_model.py#L140-L166), [5](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/train_llm_embedding.py#L150-L163), [6](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/ranker_pointwise/ranker_dataset.py#L59-L77), [7](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/ranker_pointwise/ranker_dataset.py#L59-L90), [8](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/ac1e00d1e0b9d7eea3606a8c6f7aa814f7022e99/code/ranker_listwise/ranker_model.py#L101-L117)

### 2-е место, CQYR

```mermaid
flowchart LR
    n1["1. Вопрос, правильный вариант и ответ ученика"]
    n2["2. Отдельный текст объяснения и выявленного заблуждения"]
    n3["3. Обучающие примеры, сгенерированные по каталогу ошибок"]
    n4["4. Семантический поиск среди ошибок"]
    n5["5. Ранжирование кандидатов LLM"]
    n1 --> n2
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Источники по порядку узлов. [1](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/17a1bc3825c5354b7f70adbb5124198cca448e5f/src/1.chain_of_thought/run_misunderstanding_cot_infer.py#L34-L50), [2](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/17a1bc3825c5354b7f70adbb5124198cca448e5f/src/1.chain_of_thought/run_misunderstanding_cot_infer.py#L34-L56), [3](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution), [4](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/17a1bc3825c5354b7f70adbb5124198cca448e5f/src/3.retrieval/Pipeline1/Linq-Embed-Mistral/training/semantic_search.py#L18-L26), [5](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)

### 3-е место, Waseda Pochi

```mermaid
flowchart LR
    n1["1. Извлечение 35 кандидатов по средним оценкам поиска"]
    n2["2. Вероятности токенов выбора из списка кандидатов"]
    n3["3. Усреднение оценок ранжирующих моделей"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) (ячейка 36, строка 1), [2](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) (ячейка 39, строка 239), [3](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) (ячейка 39, строка 255)

### 4-е место, takoi & charmq & kami

```mermaid
flowchart LR
    n1["1. Группировка по вопросу при присоединении фолдов"]
    n2["2. Обучаемый bi-encoder"]
    n3["3. Отдельная оценка кандидатов с отрицательными примерами того же вопроса"]
    n4["4. Синтетические данные с привязкой к ошибкам"]
    n1 --> n2
```

Источники по порядку узлов. [1](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/07bb9d3d2f9424e23a4d898196467d2bc6a29ff7/exp345.py#L537-L556), [2](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/07bb9d3d2f9424e23a4d898196467d2bc6a29ff7/exp345.py#L554-L581), [3](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/07bb9d3d2f9424e23a4d898196467d2bc6a29ff7/exp341.py#L334-L354), [4](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution)

### 5-е место, Ebi & ktr

```mermaid
flowchart LR
    n1["1. Синтетические вопросы и ответы для конкретных ошибок"]
    n2["2. Групповые фолды и диагностическое перекрытие ошибок"]
    n3["3. Поиск сложных отрицательных примеров"]
    n4["4. Контрастивное обучение bi-encoder"]
    n5["5. Семантический поиск после обучения bi-encoder"]
    n6["6. Выбор ошибки по токенам списка"]
    n2 --> n3
    n1 --> n3
    n3 --> n4
    n4 --> n5
    n5 --> n6
```

Источники по порядку узлов. [1](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/src/generate_question.py#L95-L110), [2](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/src/split_fold.py#L37-L48), [3](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/src/train_biencoder.py#L138-L160), [4](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/src/train_biencoder.py#L138-L160), [5](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/run_all.sh#L11-L19), [6](https://github.com/ebinan92/Eedi-5th-solution/blob/b87ea760251fd24239cc64ffeba9b5a7d115e809/src/inference_listwise_vllm.py#L210-L227)

### 8-е место, Yannan Chen

```mermaid
flowchart LR
    n1["1. Косинусный поиск кандидатов"]
    n2["2. Исключение положительной метки из отрицательных кандидатов"]
    n3["3. Пометка истинных и найденных ложных кандидатов"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://github.com/yannan90/kaggle-2024-Eedi-8th-place-training-code/blob/ff93ef0c8a39964eacf26a6072d1954207fba425/train/get_data.py#L267-L301), [2](https://github.com/yannan90/kaggle-2024-Eedi-8th-place-training-code/blob/ff93ef0c8a39964eacf26a6072d1954207fba425/train/get_data.py#L296-L312), [3](https://github.com/yannan90/kaggle-2024-Eedi-8th-place-training-code/blob/ff93ef0c8a39964eacf26a6072d1954207fba425/train/get_data.py#L320-L332)

## nfl-player-contact-detection

### План SuperML

```mermaid
flowchart LR
    n1["1. Целые игры и розыгрыши вне fit"]
    n2["2. Расстояние, относительная скорость и ускорение"]
    n3["3. Окна треков вокруг события"]
    n4["4. Геометрия боксов и признаки покрытия двух камер"]
    n5["5. Синхронизация треков и видео"]
    n6["6. Бустинг на текущих трекинговых признаках"]
    n7["7. Модель изображения и движения на локальных кропах"]
    n8["8. Мягкая цель на соседних отсчётах"]
    n9["9. Смесь вероятностей по внефолдовым ошибкам"]
    n10["10. Порог MCC на общих OOF-прогнозах"]
    n2 --> n3
    n2 --> n6
    n1 --> n6
    n4 --> n7
    n5 --> n7
    n1 --> n7
    n1 --> n8
    n6 --> n9
    n7 --> n9
    n9 --> n10
    n1 --> n10
```

Источники по порядку узлов. [1](receipts/case-202.json#/plan/validation), [2](receipts/case-202.json#/plan/baseline), [3](receipts/case-202.json#/plan/hypotheses/0), [4](receipts/case-202.json#/plan/hypotheses/1), [5](receipts/case-202.json#/plan/deployment_checks/1), [6](receipts/case-202.json#/plan/baseline), [7](receipts/case-202.json#/plan/hypotheses/3), [8](receipts/case-202.json#/plan/hypotheses/2), [9](receipts/case-202.json#/plan/selection_and_ensemble), [10](receipts/case-202.json#/plan/selection_and_ensemble)

### 1-е место, nvnn

```mermaid
flowchart LR
    n1["1. Дешёвый XGBoost отсеивает простые отрицательные пары"]
    n2["2. Явное выделение целевых игроков в кадре"]
    n3["3. Отдельные модели контактов с игроком и с землёй"]
    n4["4. Видеомодель для двух ракурсов и треков"]
    n5["5. XGBoost поверх предсказаний и табличных признаков"]
    n1 --> n2
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/nvnn-1st-place-solution), [2](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/nvnn-1st-place-solution), [3](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/nvnn-1st-place-solution), [4](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/nvnn-1st-place-solution), [5](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/nvnn-1st-place-solution)

### 2-е место, Team Hydrogen

```mermaid
flowchart LR
    n1["1. Канал масок целевых боксов"]
    n2["2. Временные 2D и 3D CNN"]
    n1 --> n2
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/team-hydrogen-2nd-place-solution-team-hydrogen), [2](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/team-hydrogen-2nd-place-solution-team-hydrogen)

### 3-е место, Dmytro Poplavskiy

```mermaid
flowchart LR
    n1["1. Запуск предобработки из отдельного пакета"]
    n2["2. Вызов отдельных моделей из пакета"]
    n3["3. Среднее по группам чекпойнтов"]
    n4["4. Восстановление всех строк и фиксированный порог"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://www.kaggle.com/code/dmytropoplavskiy/nfl-sub-place3) (ячейка 5, строка 1), [2](https://www.kaggle.com/code/dmytropoplavskiy/nfl-sub-place3) (ячейка 6, строка 1), [3](https://www.kaggle.com/code/dmytropoplavskiy/nfl-sub-place3) (ячейка 9, строка 3), [4](https://www.kaggle.com/code/dmytropoplavskiy/nfl-sub-place3) (ячейка 9, строка 11)

### 4-е место, Osaka Tigers

```mermaid
flowchart LR
    n1["1. Признаки расстояний между игроками"]
    n2["2. CNN-ветвь для видео"]
    n3["3. Агрегаты треков, шлемов и CNN на входе GBDT"]
    n1 --> n3
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/osaka-tigers-4th-place-solution-overall-pipeline-t), [2](https://www.kaggle.com/competitions/nfl-player-contact-detection/discussion/391719), [3](https://www.kaggle.com/competitions/nfl-player-contact-detection/writeups/osaka-tigers-4th-place-solution-overall-pipeline-t)

### 5-е место, M T S S

```mermaid
flowchart LR
    n1["1. Видеоветвь EfficientNet либо ResNeXt с временными блоками"]
    n2["2. Агрегаты последовательностей и признаки шлемов"]
    n3["3. LightGBM или XGBoost над признаками и выходами первого этапа"]
    n4["4. OOF-оценка MCC и подбор порога после усреднения"]
    n2 --> n3
    n1 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://github.com/fuumin621/Kaggle-NFL-PlayerContactDetection/blob/ecf1db1f1f878fdba2607beb74732949b1bf41a4/code/train_1st.py#L552-L585), [2](https://github.com/fuumin621/Kaggle-NFL-PlayerContactDetection/blob/ecf1db1f1f878fdba2607beb74732949b1bf41a4/code/train_2nd.py#L788-L799), [3](https://github.com/fuumin621/Kaggle-NFL-PlayerContactDetection/blob/ecf1db1f1f878fdba2607beb74732949b1bf41a4/code/train_2nd.py#L734-L749), [4](https://github.com/fuumin621/Kaggle-NFL-PlayerContactDetection/blob/ecf1db1f1f878fdba2607beb74732949b1bf41a4/code/postprocess.py#L148-L176)
