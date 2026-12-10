# Графы подходов

## rsna-knee-abnormality-detection

### План SuperML

```mermaid
flowchart LR
    n1["1. Группировка исследований по пациенту"]
    n2["2. Геометрия и выбор срезов"]
    n3["3. Общий 2D-кодировщик, пуллинг по серии"]
    n4["4. Контрольный тест внимания по срезам"]
    n5["5. Контрольный тест соседних срезов"]
    n6["6. Маска и идентичность семейства серии"]
    n7["7. Двенадцать вероятностей на исследование"]
    n8["8. Проверка macro-AUC по 12 признакам"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n2 --> n5
    n3 --> n6
    n6 --> n7
    n7 --> n8
```

Источники по порядку узлов. [1](receipts/case-103.json#/plan/validation), [2](receipts/case-103.json#/plan/hypotheses/2/preprocessing), [3](receipts/case-103.json#/plan/baseline), [4](receipts/case-103.json#/plan/hypotheses/0/controlled_change), [5](receipts/case-103.json#/plan/hypotheses/2/controlled_change), [6](receipts/case-103.json#/plan/hypotheses/1/controlled_change), [7](receipts/case-103.json#/plan/baseline), [8](receipts/case-103.json#/plan/metric_implementation_check)

### 1-е место, Team Kangaroo🦘

```mermaid
flowchart LR
    n1["1. Вероятности и разметка от чтения отчёта и МРТ"]
    n2["2. Физическая геометрия, область интереса и ориентация"]
    n3["3. Модель срезов и пуллинг в области признака"]
    n4["4. Внимание по ячейкам внутри бокса признака"]
    n5["5. Вспомогательные головы отчёта и локализации"]
    n6["6. Вероятности серий для исследования по МРТ"]
    n7["7. Ансамбль обученных групп и веток"]
    n2 --> n3
    n3 --> n4
    n3 --> n5
    n1 --> n5
    n4 --> n6
    n5 --> n6
    n6 --> n7
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/1st-place-solution), [2](https://www.kaggle.com/code/tascj0/rsna-2026-knee-box-pooling-classifier) (ячейка 4, строка 125), [3](https://www.kaggle.com/code/tascj0/rsna-2026-knee-box-pooling-classifier) (ячейка 6, строка 46), [4](https://www.kaggle.com/code/tascj0/rsna-2026-knee-box-pooling-classifier) (ячейка 6, строка 61), [5](https://www.kaggle.com/code/tascj0/rsna-2026-knee-box-pooling-classifier) (ячейка 6, строка 66), [6](https://www.kaggle.com/code/tascj0/rsna-2026-knee-box-pooling-classifier) (ячейка 10, строка 54), [7](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/1st-place-solution)

### 3-е место, DataTech Club

```mermaid
flowchart LR
    n1["1. Разметка на основе отчётов и прогноза по изображениям"]
    n2["2. Отдельное сопоставление доступных внешних меток"]
    n3["3. Расположение срезов и отбор семейств серий"]
    n4["4. Физически нормализованный кроп"]
    n5["5. 2.5D окна из соседних срезов"]
    n6["6. Вероятности по изображениям"]
    n7["7. Смешивание групп моделей и отдельных экспертов"]
    n1 --> n2
    n3 --> n4
    n4 --> n5
    n5 --> n6
    n2 --> n6
    n6 --> n7
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [2](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [3](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [4](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [5](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [6](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio), [7](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/3rd-place-solution-rsna-knee-abnormality-detectio)

### 5-е место, RB & Matheus & Tucker & Tony

```mermaid
flowchart LR
    n1["1. Проверка хешей и выполнение базовых моделей"]
    n2["2. Объединение прошедших проверку базовых прогнозов"]
    n3["3. Региональные модели с проверкой покрытия"]
    n4["4. Усреднение внутри семейства и между семействами"]
    n5["5. Добавление рангов специалиста по конкретной цели"]
    n6["6. Проверка итогового файла и переход к проверенному прогнозу"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n2 --> n4
    n4 --> n5
    n5 --> n6
    n2 --> n6
```

Источники по порядку узлов. [1](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 2, строка 14), [2](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 2, строка 271), [3](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 4, строка 78), [4](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 5, строка 45), [5](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 6, строка 23), [6](https://www.kaggle.com/code/rashmibanthia/rsna-knee-5th-place-solution-inference) (ячейка 8, строка 11)

### 10-е место, MEJAL

```mermaid
flowchart LR
    n1["1. Согласование меток из отчётов, МРТ и экспертной разметки"]
    n2["2. Контроль валидности цели на внешних исследованиях"]
    n3["3. Дистилляция отдельных OOF-учителей"]
    n4["4. Отбор серий и сортировка по физической координате"]
    n5["5. Трёхсрезовые окна в ветке CoAtNet"]
    n6["6. Последовательная агрегация и взвешивание по признаку"]
    n7["7. Разные модели оценивают исследование по МРТ"]
    n8["8. Ансамбль веток с разной супервизией и архитектурой"]
    n1 --> n2
    n1 --> n3
    n4 --> n5
    n4 --> n6
    n5 --> n7
    n6 --> n7
    n2 --> n7
    n3 --> n7
    n7 --> n8
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [2](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [3](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [4](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [5](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [6](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [7](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution), [8](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/10th-place-solution)
