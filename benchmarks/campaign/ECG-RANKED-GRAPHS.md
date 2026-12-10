# PhysioNet ECG Image Digitization, final top ten

The task reconstructs time-series waveforms from scanned and photographed traces. Teams evaluated the reconstructed signal with the challenge SNR metric. The source receipt joins verified final team places to original posts from the pinned Meta Kaggle export. Each diagram covers documented components of the final solution. [Competition and scoring](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/overview/evaluation) · [Final standings](https://www.kaggle.com/c/physionet-ecg-image-digitization/leaderboard) · [Source receipt](reports/ecg-ranked-c59.json)

| Decision | Comparisons from the top ten |
| --- | --- |
| Align the page | Compare sequential resampling with a composed raster map as used by ranks 1 and 8. Give both arms the same map and output grid. |
| Decode a thin trace | Rank 2 used fractional labels, rank 3 refined each peak parabolically and rank 6 predicted soft vertical coordinates. Keep the rectification, raster width and training split fixed. |
| Handle overlapping traces | Rank 7 gave its digitizer mask channels for the target and competing traces. Rank 8 used a separate mask for confidence filtering. Measure overlap and clean-page errors independently. |
| Combine and specialize | Rank 4 used a weighted median, rank 5 a range-triggered predictor, and ranks 7 and 9 routed based on observed input conditions. Test with aligned series and held-fold selection. |

Rank 7 reports 22.10 dB on the private board for simple averaging and 22.48 dB after routing based on image embeddings. That comparison belongs to the submitted pipeline and its original splits. A follow-up paper holds rectification fixed in its comparison and reports two gains from adding a training-only crossing head. The paper used 98 development records, with improvements around steep events and deterioration elsewhere. Recommended comparisons keep record groups intact and report region-level errors under both update-matched and time-matched budgets. [Rank 7 writeup](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548) · [Crossing-aware digitization study](https://ceur-ws.org/Vol-4346/paper16.pdf)

## Pipelines

### Rank 1, YUAN High-Tech

```mermaid
flowchart LR
    n1["1. Compare high-resolution homography followed by remapping with a single remap of the original image"]
    n2["2. Concatenate image intensity and coordinate channels"]
    n3["3. Predict waveforms directly from four spatial or channel partitions of backbone features"]
    n4["4. Crop the covered time interval and resample to the requested length in the Fourier domain"]
    n5["5. Correct overlapping signals and apply consistency equations only when residuals are small"]
    n6["6. Weight ten members with different backbones, feature partitions and output lengths"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584), [6](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669584)

### Rank 2, Takashi Someya

```mermaid
flowchart LR
    n1["1. Reuse the public page orientation and rectification stages"]
    n2["2. Encode fractional heights as mass on the two neighboring pixels on a 500 Hz grid"]
    n3["3. Encode four series with shared weights and fuse features before mask decoding"]
    n4["4. Use a separate full-image segmentation model"]
    n5["5. Recover the trace from per-column weighted positions and handle resampling and gaps"]
    n1 --> n3
    n2 --> n3
    n1 --> n4
    n2 --> n4
    n3 --> n5
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669871), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669871), [3](https://github.com/someya-takashi/physionet-image-digitization/blob/9a7ce35b6cb80529c3555efdee434bbbf76a9baf/src/models/series_model.py#L278-L299), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669871), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669871)

### Rank 3, Tang

```mermaid
flowchart LR
    n1["1. Increase effective horizontal sampling by remapping directly from the source image"]
    n2["2. Train on thin signal targets rendered from the known waveforms"]
    n3["3. Fit high-resolution segmentation models and combine ConvNeXt V2 and HRNet mask probabilities"]
    n4["4. Refine integer peaks with a local parabola and interpolate low-confidence gaps"]
    n5["5. Fuse the overlapping short and long Lead II estimates"]
    n1 --> n3
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669668), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669668), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669668), [4](https://github.com/tanghaozhe/physionet-ecg-image-digitization-3rd-place/blob/f2b4ac2823007e3fb387a7e188e748ad832bb2b7/utils/postprocess.py#L19-L55), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669668)

### Rank 4, tomoon33

```mermaid
flowchart LR
    n1["1. Locate grid intersections and infer orientation"]
    n2["2. Assign stable row and column indices with a nearby vote around each intersection"]
    n3["3. Unwarp and split the image into four strips using indexed coordinates"]
    n4["4. Regress waveform values directly from the four strip representations"]
    n5["5. Aggregate predictions with a weighted median to reduce large isolated errors"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669897), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669897), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669897), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669897), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669897)

### Rank 5, Đăng

```mermaid
flowchart LR
    n1["1. Correct orientation and predict indexed grid and anchor keypoints using five folds"]
    n2["2. Register the grid and crop individual leads on the template coordinate system"]
    n3["3. Use full-resolution fine features and a half-resolution main encoder in the waveform heatmap model"]
    n4["4. Combine the two full-range head variants and fuse the overlapping Lead II segment"]
    n5["5. Switch to a higher-range waveform predictor near the primary heatmap representation limit"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670227), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670227), [3](https://github.com/dangnh0611/kaggle_ecg_digitization/blob/8358d5b09a5b9519275e9b54c11716da5752a9d6/src/ecg/model/signal_fine_heatmap_model.py#L296-L319), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670227), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670227)

### Rank 6, AnnieGo

```mermaid
flowchart LR
    n1["1. Keep the earlier alignment pipeline and optimize the final signal reconstruction stage"]
    n2["2. Predict voltages using a differentiable soft expectation over the height of the rectified strip"]
    n3["3. Use Fourier-domain resampling with a common intermediate target length"]
    n4["4. Use a horizontal-flip inference view in the final 5120-sample comparison"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669562), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669562), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669562), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669562)

### Rank 7, Pixels2Pulses

```mermaid
flowchart LR
    n1["1. Render signal pages with labeled leads and photographic artifacts to train earlier stages"]
    n2["2. Normalize orientation and detect, crop and segment leads in two passes"]
    n3["3. Use RGB plus target and competing-lead mask channels before a 1D decoder"]
    n4["4. Predict a waveform from patch embeddings with progressively wider input strips"]
    n5["5. Detect unfamiliar image types with distance to training embedding centroids"]
    n6["6. Average branch predictions and suppress a specialist on detected out-of-distribution images"]
    n1 --> n2
    n2 --> n3
    n2 --> n4
    n3 --> n6
    n4 --> n6
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548), [6](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669548)

### Rank 8, Imanishi&James&Liu

```mermaid
flowchart LR
    n1["1. Apply independently developed page corrections, including a one-pass remap branch"]
    n2["2. Decode voltage from heads that predict per-column vertical positions"]
    n3["3. Mask conflicting lead clusters using a separate segmentation output before interpolation"]
    n4["4. Extract an alternative signal from independently trained segmentation and alignment pipelines"]
    n5["5. Weight the three independently developed signal estimates"]
    n1 --> n2
    n2 --> n3
    n1 --> n4
    n3 --> n5
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669740), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669740), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669740), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669740), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/669740)

### Rank 9, YumeNeko

```mermaid
flowchart LR
    n1["1. Match a template across rotations and refine detected-grid correspondence with assignment and neighbor expansion"]
    n2["2. Rectify from the matched control points using piecewise affine transforms"]
    n3["3. Classify observable image types to route screen images to a specialist"]
    n4["4. Mix top- and bottom-biased coordinate expectations with a learned gate"]
    n5["5. Use a further fine-tuned model on identified screen images, retain the shared model on other types"]
    n6["6. Average the selected views and combine three reconstruction variants"]
    n1 --> n2
    n2 --> n4
    n4 --> n5
    n3 --> n5
    n5 --> n6
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169), [6](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670169)

### Rank 10, Giba

```mermaid
flowchart LR
    n1["1. Estimate a coarse homography from YOLO keypoints"]
    n2["2. Rectify with indexed grid masks or triangulated intersection points"]
    n3["3. Extract smaller lead crops to manage segmentation memory"]
    n4["4. Predict a waveform trace mask for each lead crop"]
    n5["5. Decode the vertical maximum in each column as the waveform location"]
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

Sources in node order. [1](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670262), [2](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670262), [3](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670262), [4](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670262), [5](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/670262)
