# Read pipeline dependencies from competition source

SuperML extracts partial graphs from pinned Python and notebook source. Each edge stores both method IDs, exact source coordinates and the SHA-256 of the file.

| Relation | Evidence required |
| --- | --- |
| `passes_explicit_value` | Python assignments or supported calls carry an intermediate value into another recognized step |
| `declared_step_order` | Adjacent supported objects appear in a declared pipeline or sequence, including vision transforms |
| `uses_fitted_estimator` | A recognizable estimator binding carries a fit into a later transform or prediction |
| `declared_model_output` | A functional model lists outputs whose known symbolic roots match its input declaration |
| `wraps_declared_layer` | A supported wrapper receives an explicit Keras layer |
| `declared_training_setting` | An explicit optimizer, loss or callback is associated with a subsequent fit call on the same Keras model binding |
| `uses_declared_estimator` | A supported cross-validation API receives a known estimator constructor |
| `uses_declared_splitter` | A supported cross-validation API receives a known splitter |
| `scores_predictions` | A recognized scorer receives a tracked prediction in its prediction argument |
| `declared_component` | A recognized layer or transform is explicitly included in an ordered container |
| `declared_candidate` | A recognized transform is explicitly listed in a stochastic choice or random-order container |
| `uses_declared_recipe` | A call resolves to the same tracked transform or sequence declaration |

The extractor checks imports and assignment bindings. For direct PyTorch modules, it follows recognized layer fields from initialization into forward calls, including supported functional transforms and tensor merges. It handles scikit-learn holdouts and fold indices, selected pandas operations, explicit LightGBM and XGBoost input wrappers, and simple NumPy prediction averages. Notebook cells are read in stored order. Unknown control-flow joins and notebook magics stop value tracking. Dynamic calls, custom layers, control-flow joins and the exact submitted configuration still need source review. The analysis parses code without running it. See [scikit-learn Pipeline](https://scikit-learn.org/1.7/modules/generated/sklearn.pipeline.Pipeline.html), [GroupKFold](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GroupKFold.html) and [PyTorch modules](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Module.html).

For Keras and TensorFlow Keras, the extractor follows symbolic calls, branches, merges, explicit application outputs and registered training settings. A sequential model can be built from a declared list or from explicit `add` calls through a tracked alias. An opaque layer clears the trace across that step. Multiple types of loss may share one compile source location, so occurrence identity includes the method. Activation arguments fused into another layer remain available at the original call site. See [the Keras Functional API](https://keras.io/guides/functional_api/), [Sequential models](https://keras.io/guides/sequential_model/) and [training APIs](https://keras.io/api/models/model_training_apis/).

## Query the index

```bash
python -m ml_system.campaign.research_index code-graphs icecube-neutrinos-in-deep-ice
python -m ml_system.campaign.research_index repository-graphs freesound-audio-tagging
python -m ml_system.campaign.research_index pipeline icecube-neutrinos-in-deep-ice 2
python -m ml_system.campaign.research_index search 'grouped folds and out-of-fold history' \
  --exclude amex-default-prediction
```

The first command returns one partial graph per pinned file, with occurrence nodes and typed edges. The repository query links a relative output path to a matching input path within one pinned revision. It requires a compatible format and a single recognized writer. Check the actual working directory and run order before relying on a handoff. The ranked query returns the reviewed competition pipeline. A cited source stores the writeup URL, team ID, rank and post hash in `cited_in`. The rank belongs to the citing team. The `--ranked-only` switch requires a separate placement attribution for the source. Search suppresses held-contest material and copies of its source that share the same digest or URL.

## Ranked pipelines added

- **American Express, first place.** Grouped statement models produce out-of-fold histories for customer models. The final submission combines four boosters and neural networks. The portable experiment is to add one out-of-fold history to a fixed aggregate control and hold out complete customers. [Team report](https://www.kaggle.com/competitions/amex-default-prediction/discussion/348111) · [Grouping and blend implementation](https://github.com/jxzly/kaggle-american-express-default-prediction-1st-solution/tree/03b86f584bb61a34e31eb6343bd33ae753a92c02)
- **IceCube, second place.** Similar-length batches reduce padding. The model learns a 3D direction and the ensemble blends vectors before translating them into angles. A matched comparison can test sampling efficiency independently of learning the direction. [Team report](https://www.kaggle.com/competitions/icecube-neutrinos-in-deep-ice/discussion/402882) · [Prediction implementation](https://github.com/drhb/icecube-2nd-place/blob/484cdcfed01af5255dce148122b095a7427ec1cb/predict.py#L117-L154)
- **PlantTraits, first place.** Image and tabular features feed direct trait regression and auxiliary species classification. The team decodes class probabilities into trait predictions and blends the heads. Any reuse of target-derived classes requires forming the class vocabulary inside each fit fold. [Team report](https://www.kaggle.com/competitions/planttraits2024/discussion/510393) · [Model implementation](https://github.com/dysdsyd/planttraits2024/blob/62bc55fa4735872fbc446f607c78579e938cc2bc/src/fgvc/models/plant_traits_model.py#L218-L257)

All three placements were matched to the team and original writeup through the verified Meta Kaggle join. [Reviewed graph records](c52-ranked-pipelines.json) · [Coverage and source audit](reports/code-flow-c52.json)

## Additional ranked examples

- **Freesound, eighth place.** The log-mel classifier initializes a second model that also consumes PCA features. The PCA script writes arrays used by both training and prediction. The classifier pools probabilities in log space across checkpoints and views. [Team report](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/64262)
- **Google Universal Image Embedding, first and second place.** Both teams started from pretrained visual encoders and reported adjusting the backbone more slowly than the head. First place used head warm-up and a final product-domain stage. Its final ViT-H configuration dropped the ensemble explored earlier. Second place configured an explicit backbone learning-rate multiplier. Their final places describe the complete systems. [First place](https://www.kaggle.com/competitions/google-universal-image-embedding/discussion/359316) · [Second place](https://www.kaggle.com/competitions/google-universal-image-embedding/discussion/359525)
- **AI-generated text detection, sixth place.** A frozen language model produced entropy statistics. The train script saved feature scaling and an estimator fitted to human-written examples. Prediction reused both. [Team report](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831)
- **TensorFlow Speech Recognition and Word2Vec NLP, third place in each.** The speech solution exported teacher labels for controlled pseudo-label training and a clean-label fine-tuning branch. The sentiment solution combined a supervised sparse model, document vectors and a recurrent model. Any reuse of unlabeled evaluation inputs depends on the destination rules. [Speech report](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722) · [Sentiment report](https://www.kaggle.com/competitions/word2vec-nlp-tutorial/discussion/14966)

The research index includes [all six ranked records](c53-ranked-pipelines.json) and a [measured comparison](reports/code-flow-c53.json). With the same 5,992 source records, expanding tensor tracing raised coverage from 606 to 721 partial graphs. The code pass recognized 26 cross-file handoff candidates. An experimental rule pass over original writeups found 31 candidate dependencies in 17 posts. It remains a local research result because coverage was sparse and the initial rules misattributed some citations.

## Keras coverage and ranked pipelines

On the same 5,992 pinned source records, extending the tracer increased coverage from 721 to 944 partial graphs. The original source scan found 485 files with Keras or TensorFlow Keras indicators. Of those, 435 had no graph in the previous snapshot. The final index also includes a new source wave seeded by original competition writeups. [Matched comparison and collection receipts](reports/code-flow-c54.json)

The seven newly reviewed solutions cover demand forecasting, insurance classification, music recommendation, marketplace price prediction, vehicle segmentation, satellite image tagging and particle-event reconstruction. The [graph records](c54-ranked-pipelines.json) distinguish the ranked team report from the exact published code scope. For example, the Porto Seguro notebook and tree scripts anchor standalone components. The checked averaging script reads two files but repeats the same source in the weighted expression, so the graph records the separate branches.

The Rossmann study adds a [registered transfer hypothesis](idea-cards.json) for fit-only entity embeddings on forward-time data. Its paper compares chronological and shuffled samples. The chronological neural comparison reports MAPE of 0.101 with one-hot inputs and 0.093 with embeddings. Both rounded scores were 0.070 on the shuffled panel. These are paper benchmark results on a subsample, with a different metric from the official contest. [Entity Embeddings of Categorical Variables, Tables III and IV](https://arxiv.org/pdf/1604.06737v1#page=7)

## Extend input and evaluation coverage

The tracer now connects explicit table readers and concatenation with preprocessing and model calls. Recognized scikit-learn cross-validation calls retain the declared estimator and splitter. A score function can be linked to an explicit prediction binding. Verify group isolation and official metric parity separately. [pandas I/O](https://pandas.pydata.org/pandas-docs/stable/reference/io.html) · [scikit-learn model validation API](https://scikit-learn.org/1.7/api/sklearn.model_selection.html)

On the same 6,469 pinned files, the expanded tracer found 1,244 partial graphs across 738 contests, compared with 1,016 across 654 before the change. Adding 1,634 files from existing pinned repositories raised measured coverage to 1,473 source graphs across 751 contests. The graph count represents 1,437 different file digests. The call-location audit checked 21,180 endpoints against the parsed source. [Matched comparison and collection receipts](reports/code-flow-c55.json)

The ranked index includes the complete [Google Fast or Slow top ten](RUNTIME-RANKED-GRAPHS.md). The set covers compact tabular and MLP baselines alongside graph pruning, candidate-conditioned attention, and multiple ranking objectives.

## Vision transform and model compositions

The parser recognizes supported Torchvision and Albumentations transforms, explicit nested composition, direct image decoding, and calls through tracked recipe bindings. Stochastic choice and randomized ordering have dedicated membership edges. A known ordered step separated by an opaque transform has no direct order edge to the step beyond it. PyTorch sequential model fields can pass data from a known input layer through the stack to the next call. [Torchvision transforms](https://docs.pytorch.org/vision/stable/transforms.html) · [Albumentations pipelines](https://albumentations.ai/docs/2-core-concepts/pipelines/) · [PyTorch Sequential](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Sequential.html)

On the same 8,102 pinned source records, partial graph coverage rose from 1,473 to 1,673. Capturing 3,311 additional file receipts from pinned repositories raised coverage to 2,166 source graphs across 790 contests, representing 2,067 distinct source digests. The replay matched 42,372 endpoints to parsed calls. [C56 source, recovery and replay receipts](reports/code-flow-c56.json)

## Rebuild or expand coverage

The two plan commands read the local Meta Kaggle catalogue. The queues cycle through contests so that a first pass spreads across competitions. Keep a slice of each plan with its capture receipts.

```bash
python -m ml_system.campaign.ranked_sources linked-notebooks /path/to/primary-writeups.sqlite3 \
  > linked-notebooks.json
python -m ml_system.campaign.ranked_sources linked-repositories /path/to/primary-writeups.sqlite3 \
  > linked-repositories.json

python -m ml_system.campaign.collect_sources selected-repositories.json source-cache github-receipts.json \
  --resolve-public-head --max-files-per-entry 8
python -m ml_system.campaign.kaggle_sources selected-notebooks.json notebook-cache notebook-receipts.json
python -m ml_system.campaign.code_flow github-receipts.json source-cache source-flow.sqlite3 \
  --additional notebook-receipts.json notebook-cache
python -m ml_system.campaign.file_flow github-receipts.json source-cache file-flow.sqlite3
```

To extend a prior capture, use the [pinned repository plan](source-repositories-expanded-c55.json) and supply the earlier manifests as repeated `--prior-receipts` arguments. The higher file limit selects a larger prefix of each repository tree. Only files with missing receipts at the exact revision and attribution are downloaded.

The [next pinned batch](source-repositories-expanded-c56.json) uses the same file limit of 22 per repository scope. Its measured run used a separate 4 MiB incremental cap per scope and rechecked cache races and transient fetch errors. See the collection receipts for the remaining capped paths.

GitHub capture records full commits and verifies blob hashes. Kaggle capture requires competition attribution in notebook metadata and records the source digest. The notebook collector stops on HTTP 429. Use `--flows source-flow.sqlite3` and `--handoffs file-flow.sqlite3` together with the other [index build inputs](RESEARCH-INDEX.md#build-or-extend-the-snapshot). The bundled database carries the derived records. Raw writeups, notebook data and downloaded code are kept outside the repository.
