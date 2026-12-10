# Графы подходов

## arc-prize-2026-arc-agi-2

### План SuperML

```mermaid
flowchart LR
    n1["1. Компоненты и относительные признаки"]
    n2["2. Поиск в конечном словаре правил"]
    n3["3. Сравнение с каждым показанным примером"]
    n4["4. Два различных выходных массива"]
    n5["5. Точное совпадение хотя бы одной попытки"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Источники по порядку узлов. [1](receipts/case-101.json#/plan/hypotheses/0), [2](receipts/case-101.json#/plan/baseline), [3](receipts/case-101.json#/plan/baseline), [4](receipts/case-101.json#/plan/hypotheses/2), [5](receipts/case-101.json#/plan/metric_implementation_check)

### 1-е место, Yi-Chia Chen @ Fields Model

```mermaid
flowchart LR
    n1["1. Две независимые сессии и дополнительные решатели"]
    n2["2. Проверка решателя на показанных примерах"]
    n3["3. Отдельный разбор предложенных программ"]
    n4["4. Дополнительная попытка при разногласии проверенных решений"]
    n5["5. Два разных валидных выхода"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n4
    n4 --> n5
    n3 --> n5
```

Источники по порядку узлов. [1](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=13), [2](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L820-L827), [3](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L830-L836), [4](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L2450-L2467), [5](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L795-L814)

### 2-е место, Tufa Labs

```mermaid
flowchart LR
    n1["1. Долгоживущий Python REPL на задачу"]
    n2["2. Приоритет задач, потративших меньше токенов"]
    n1 --> n2
```

Источники по порядку узлов. [1](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc2/README.md#L1-L13), [2](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc2/packages/duck/src/duck/presets.py#L250-L269)

### 3-е место, I have an overfitting problem

```mermaid
flowchart LR
    n1["1. Генерация правила с инструментом Python"]
    n2["2. Исполнение программы на train-парах и проверка ответов"]
    n3["3. Инструмент принимает программу или выходные сетки"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/WRITEUP.md), [2](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/submission.ipynb#L764-L780), [3](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/submission.ipynb#L783-L808)

### 4-е место, okiek

```mermaid
flowchart LR
    n1["1. Новый Python sandbox при каждом вызове"]
    n2["2. Вывод правила с проверкой на демонстрациях"]
    n3["3. Офлайн-инференс в вычислительном лимите Kaggle"]
    n1 --> n2
    n1 --> n3
```

Источники по порядку узлов. [1](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/repl_prompt.py#L3-L10), [2](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/repl_prompt.py#L3-L10), [3](https://github.com/notnitsuj/arcagi2_flashnext_dots3/tree/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext)

### 5-е место, Majkel1337

```mermaid
flowchart LR
    n1["1. Параллельное исполнение, кэширование и speculative decoding"]
    n2["2. Единый дедлайн, ограничение токенов и очередь сессий"]
    n3["3. Повторные сессии после основного прохода"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission) (строка 876), [2](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission) (строка 1135), [3](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission) (строка 1140)
