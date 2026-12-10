# Image Matching Challenge and Open Polymer Prediction

The diagrams show documented pipeline steps of the still-accessible top-ten solutions. Step-level claims record the author source or a pinned code anchor.

## image-matching-challenge-2025

[Leaderboard](https://www.kaggle.com/competitions/image-matching-challenge-2025/leaderboard)

Placements still awaiting source review are 5.

### 1-е место, ns64

```mermaid
flowchart LR
    n1["1. Union of global descriptor neighborhoods produces a candidate graph"]
    n2["2. Combine semi-dense matches with keypoints supplied to the same matcher"]
    n3["3. Pass verified local correspondences into multi-reconstruction SfM"]
    n4["4. Split independent scenes by dataset and run separate device workers"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025/blob/07b5695b99a8ae4725d5d952f0065c2157fadd7d/REPORT.md#L46-L66), [2](https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025/blob/07b5695b99a8ae4725d5d952f0065c2157fadd7d/REPORT.md#L69-L83), [3](https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025/blob/07b5695b99a8ae4725d5d952f0065c2157fadd7d/REPORT.md#L30-L35), [4](https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025/blob/07b5695b99a8ae4725d5d952f0065c2157fadd7d/kernel.py#L45-L60)

### 2-е место, Nazarko99

```mermaid
flowchart LR
    n1["1. Use inexpensive downsized matching to keep plausible pairs"]
    n2["2. Use learned keypoint matching and SIFT on retained pairs"]
    n3["3. Rematch local crops around clouds of initial correspondences"]
    n4["4. Filter combined correspondences with robust geometry"]
    n5["5. Cluster and recover camera poses using COLMAP"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution), [4](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution), [5](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution)

### 3-е место, Roni Heka

```mermaid
flowchart LR
    n1["1. Use DINOv2 neighbors to shortlist likely image pairs"]
    n2["2. Evaluate rotation variants of candidate views"]
    n3["3. Combine tiled image matches with original-image matches"]
    n4["4. Pass correspondences to pycolmap to register views"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/583401), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/583401), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/583401), [4](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/583401)

### 4-е место, xtcpete

```mermaid
flowchart LR
    n1["1. Align orientations before extracting matching features"]
    n2["2. Shortlist candidates with NetVLAD using bounded scene-relative counts"]
    n3["3. Reject selected unreliable pairs with a learned classifier"]
    n4["4. Merge RDD and LightGlue matches at two input sizes"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959), [4](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959)

The author table reports 45.16 private before pair removal and 45.15 afterwards. Pair removal alone gave no measured gain in this sequence. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959)

The author table reports 45.48 before and 47.88 after adding TTA on the private board. This follows earlier changes and is evidence for that pipeline. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582959)

### 6-е место, Never happen 🥇 ➡ 🥈 😢

```mermaid
flowchart LR
    n1["1. Estimate each image orientation and rotate to a common reference"]
    n2["2. Match each pair cheaply and retain a scene-size-dependent fraction"]
    n3["3. Refine dense correspondence regions at higher resolutions"]
    n4["4. Add matches from image quadrants to widen coverage"]
    n5["5. Reconstruct from the retained and refined pair set"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n5
    n4 --> n5
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution), [4](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution), [5](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution)

The author tuned on the public board and reports broad score ranges. Treat the cropping and tiling changes as hypotheses for a scene-held ablation. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution)

### 7-е место, KaQlN

```mermaid
flowchart LR
    n1["1. Correct pair orientation and evaluate all image pairs"]
    n2["2. Use geometric inlier counts to score the pair graph"]
    n3["3. Threshold verified pair edges and take connected components"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/kaqln-7th-place-solution), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/kaqln-7th-place-solution), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/kaqln-7th-place-solution)

### 8-е место, yangyefd

```mermaid
flowchart LR
    n1["1. Use CLIP similarity to restrict candidate images"]
    n2["2. Compute initial local correspondences with GIM-LightGlue"]
    n3["3. Rematch the overlap region using ALIKE-LightGlue"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/yangyefd-8th-place-solution), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/yangyefd-8th-place-solution), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/yangyefd-8th-place-solution)

The author reports a public increment after replacing DINO in this pipeline and notes scene confusion on challenging stair images. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/yangyefd-8th-place-solution)

### 9-е место, ymg_aq

```mermaid
flowchart LR
    n1["1. Use DINOv2 for larger datasets and exhaustive pairs for small ones"]
    n2["2. Cluster correspondence locations to find crops and increase resolution on selected pairs"]
    n3["3. Merge matches and use RANSAC to remove outliers"]
    n4["4. Use verified matches, geometry and multiple initializations for reconstruction"]
    n5["5. Balance scenes across GPUs with a cost proxy proportional to image count squared"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri), [4](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri), [5](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri)

One author-reported filtered setting scored 44.69 private versus 41.74 for exhaustive matching. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri)

### 10-е место, Team Sony Matching

```mermaid
flowchart LR
    n1["1. Use ALIKED as the primary extractor and local matchers with scale and rotation robustness"]
    n2["2. Filter matches and low-confidence pairs with MAGSAC++"]
    n3["3. Export filtered correspondences to pycolmap for camera estimation"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582898), [2](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582898), [3](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582898)

The author reports excluding extra extractors after local gains failed to carry to the leaderboard. [Author report](https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/582898)

## neurips-open-polymer-prediction-2025

[Leaderboard](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/leaderboard)

Placements still awaiting source review are 6, 7, 9, 10.

### 1-е место, James Day

```mermaid
flowchart LR
    n1["1. Canonicalize external compounds and filter exact and near overlap"]
    n2["2. Mix transformed and original external labels, screen large disagreements, and retain source weights"]
    n3["3. Combine branches trained on sequence, tabular and molecular encodings"]
    n4["4. Adjust the ensemble prediction for one property based on the observed distribution mismatch"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Источники по порядку узлов. [1](https://github.com/jday96314/NeurIPS-polymer-prediction/blob/a7a2bc90e6f5e6f1f3e00ab556e4f7ff555aae53/bert/dataset.py#L238-L267), [2](https://github.com/jday96314/NeurIPS-polymer-prediction/blob/a7a2bc90e6f5e6f1f3e00ab556e4f7ff555aae53/bert/dataset.py#L273-L303), [3](https://github.com/jday96314/NeurIPS-polymer-prediction/blob/a7a2bc90e6f5e6f1f3e00ab556e4f7ff555aae53/README.md#L5-L20), [4](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/1st-place-solution)

The author reports weighted MAE of 0.089 private before and 0.075 after postprocessing. The threshold selection relied in part on leaderboard feedback. Use independent labelled calibration in transfers. [Author report](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/1st-place-solution)

### 2-е место, Ezra

```mermaid
flowchart LR
    n1["1. Combine predictions from public notebooks"]
    n2["2. Adjust one property prediction after model ensembling"]
    n1 --> n2
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/2nd-place-solution), [2](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/2nd-place-solution)

The author chose the submitted shift on public leaderboard feedback. A later analysis identified different shifts with stronger private results. These observations cannot select a transform for a new task without independent labelled calibration. [Author report](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/2nd-place-solution)

### 3-е место, Ghy HUST CS

```mermaid
flowchart LR
    n1["1. Construct periodic molecular graphs and invariant fingerprints"]
    n2["2. Feed pooled graph embeddings and target-specific fingerprint features to property heads"]
    n3["3. Score only observed properties using target-specific weights"]
    n4["4. Apply each fold&#x27;s stored property-specific prediction map before the fold mean"]
    n5["5. Group alternate encodings and average predictions by original example"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Источники по порядку узлов. [1](https://github.com/fresnellll/kaggle-NeurIPS-polymer-prediction-solution/blob/f385d220d348283792c9f3dc8ed4ab0619e6f7c4/src/predict.py#L127-L139), [2](https://github.com/fresnellll/kaggle-NeurIPS-polymer-prediction-solution/blob/f385d220d348283792c9f3dc8ed4ab0619e6f7c4/src/train.py#L75-L103), [3](https://github.com/fresnellll/kaggle-NeurIPS-polymer-prediction-solution/blob/f385d220d348283792c9f3dc8ed4ab0619e6f7c4/src/train.py#L57-L68), [4](https://github.com/fresnellll/kaggle-NeurIPS-polymer-prediction-solution/blob/f385d220d348283792c9f3dc8ed4ab0619e6f7c4/src/predict.py#L144-L171), [5](https://github.com/fresnellll/kaggle-NeurIPS-polymer-prediction-solution/blob/f385d220d348283792c9f3dc8ed4ab0619e6f7c4/src/predict.py#L173-L180)

### 4-е место, Felipe Ferreira

```mermaid
flowchart LR
    n1["1. Combine repeat-unit topology, ring features and conformer descriptors"]
    n2["2. Fit separate boosted trees on tabular structure descriptors"]
    n3["3. Set an asymmetric quantile objective on selected targets"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/4th-place-solution-lightgbm-with-smiles-derived-fe), [2](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/4th-place-solution-lightgbm-with-smiles-derived-fe), [3](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/4th-place-solution-lightgbm-with-smiles-derived-fe)

### 5-е место, Suleyman Bilgin

```mermaid
flowchart LR
    n1["1. Use grouped cross-validation and OOF investigation"]
    n2["2. Feed predictions from better-observed properties into downstream property models"]
    n3["3. Combine an analytical estimate with the corresponding ML prediction"]
    n1 --> n2
    n2 --> n3
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/a-hybrid-physicsmachine-learning-framework-for-pol), [2](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/a-hybrid-physicsmachine-learning-framework-for-pol), [3](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/a-hybrid-physicsmachine-learning-framework-for-pol)

The position is verified. Individual OOF effects and exact OOF construction of upstream features are not given in this report. [Author report](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/a-hybrid-physicsmachine-learning-framework-for-pol)

### 8-е место, Dmitry Uarov

```mermaid
flowchart LR
    n1["1. Compare measurements on entities shared between external and primary sources"]
    n2["2. Split similarity clusters and purge highly similar fitting examples within each evaluation fold"]
    n3["3. Use Mordred descriptors and select fingerprints separately by property"]
    n4["4. Train a property-specific TabM learner on the harmonized features and labels"]
    n1 --> n4
    n2 --> n4
    n3 --> n4
```

Источники по порядку узлов. [1](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/8th-place-solution-no-tg-post-processing), [2](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/8th-place-solution-no-tg-post-processing), [3](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/8th-place-solution-no-tg-post-processing), [4](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/8th-place-solution-no-tg-post-processing)

The author excluded tree components due to high fold variability and small incremental ensemble signal. Matched numbers are unavailable. [Author report](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/8th-place-solution-no-tg-post-processing)
