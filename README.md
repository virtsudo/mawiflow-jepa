# mawiflow-jepa

Code for the Master's thesis **JEPA Representation Learning for Intrusion Detection on Real-World
Drifting Network Traffic** (Politecnico di Torino, 2026) —
[webthesis.biblio.polito.it/42500](https://webthesis.biblio.polito.it/42500/).

The Anomaly Detection Classifier (ADC) is standard practice in Intrusion Detection Systems. It is
trained to map raw features of network flow records to binary labels, using a dataset collected in
a single time period. Network traffic, however, keeps evolving after the training data is
collected: the same feature values come to carry different labels, so the feature–label relation
the ADC was fitted on no longer holds — a shift known as concept drift. The raw features are the
only input the ADC has, so under drift it misclassifies traffic from later periods and its accuracy
falls. What is needed is a model that classifies flows correctly under concept drift without
refitting on new traffic.

In this work the ADC is fitted on learned representations rather than raw features. The
representations are produced by the context encoder of a self-supervised **JEPA** (Joint Embedding
Predictive Architecture) model, pre-trained on the flow records without labels. The encoder is
frozen, and the same standard shallow classifiers are fitted in two arms — one on its
representations and one, as a control, directly on the raw features — so that the comparison turns
on the representation alone. Learned from the traffic itself, these representations are not fitted
to the label relation that drifts. Three labeled samples are taken from **MAWIFlow**, real backbone
traffic recorded in January 2011, 2016 and 2021, years far enough apart for drift to be observable.
Both arms are evaluated in domain and across years, and in a cross-year pair nothing is refitted on
the target year. Because the class balance varies between years, the comparison rests on the
threshold-free metrics.

---

## 1. Findings

Reported in Chapter 5 of the thesis:

- **In domain the two arms are level.** The mean difference between them is under half a hundredth
  of F1; the only classifier that moves appreciably is the logistic regression, which gains between
  2.5 % and 5 % of F1.
- **Across years the representation does not reduce degradation.** On the one pair of years where
  the comparison is sound, 2016 and 2021, it degrades less than the raw features in two of eight
  comparisons and more in six.
- **The one large cross-year gain lies on the 2011 sample.** Fitted on 2011 and evaluated on 2021,
  the representation arm is well above the raw arm, but the 2011 sample is concentrated on three
  days of its month and every classifier in both arms scores below chance against it, so the thesis
  does not build on it.
- **What the representation provides is linear separability.** Fitted on it, a logistic regression
  removes 58 %, 58 % and 74 % of its ROC-AUC shortfall to XGBoost on the raw features (2011, 2016,
  2021).

---

## 2. Data

Three samples of the [MAWIFlow benchmark](https://github.com/TheLurps/MAWIFlow) (Schraven et al.,
arXiv:2506.17041): CICFlowMeter flow records of the MAWI trans-Pacific backbone link, labeled by
MAWILab, about three million flows each. Benign is mapped to 0 and every other MAWILab label
(anomalous, suspicious, notice) to 1.

| Sample | Benign | Anomalous | Suspicious | Notice | Positive rate |
|---|---:|---:|---:|---:|---:|
| 2011-01 | 863,018 | 1,616,188 | 439,459 | 81,335 | 71.23 % |
| 2016-01 | 2,382,820 | 496,104 | 121,076 | – | 20.57 % |
| 2021-01 | 1,481,712 | 1,217,457 | 300,831 | – | 50.61 % |

The data is **not** part of this repository. Place the three files under `data/` at the repository
root, with exactly these names:

```
data/cicflowmeter_sample_2011-01_n3_000_000.parquet
data/cicflowmeter_sample_2016-01_n3_000_000.parquet
data/cicflowmeter_sample_2021-01_n3_000_000.parquet
```

---

## 3. Design

### 3.1 Two arms

| Arm | Classifier input |
|---|---|
| raw | the 66 preprocessed inputs of a flow record |
| representation | the 256-dimensional output of the frozen JEPA context encoder |

Everything else — samples, split, seed, preprocessing, classifiers, metrics — is identical between
the arms.

### 3.2 Pipeline

```
parquet → stratified 80/20 split → preprocess (fitted on the 80 %)
                                    │
                                    ├─ pre-train   JEPA on the 80 %, labels unused        → out/checkpoints/jepa_checkpoint_{year}.pt
                                    ├─ down-stream frozen encoder → 4 classifiers on 80 %  → out/metrics/{year}_{Model}.joblib
                                    └─ test        20 % of every year, threshold 0.5       → out/metrics/{year}.csv + plots
```

Each sample is shuffled once with seed `3407` and split 80 / 20, stratified on `Label`. Everything
that is fitted — scalers, encoder, classifiers — is fitted on the training portion of one year only.
The fitted year is then evaluated on the test portion of all three years, giving nine train → test
pairs per arm. No traffic from any other year is seen during pre-training or classifier fitting.

### 3.3 Preprocessing

`jepa/preprocessors/`. Of the 76 flow measurements, 13 that carry no information (constant across
all three samples, byte-identical copies of another column, or near-constant) are left out. The
remaining 63 are scaled per group; `Protocol` is one-hot encoded.

| Group | Transform | Features | Clip |
|---|---|---:|---|
| A | RobustScaler, 1–99 quantile range | 1 | ±5 |
| B | RobustScaler, 1–99 quantile range | 17 | ±5 |
| C | QuantileTransformer, normal output | 33 | none |
| D | QuantileTransformer, normal output | 12 | none |
| | Protocol one-hot (0, 6, 17) | 3 | |
| | **Model input** | **66** | |

Infinite values are rewritten as missing and rows with missing values are dropped. A protocol value
outside {0, 6, 17} raises an error rather than being silently encoded.

### 3.4 JEPA model

| Component | Form |
|---|---|
| Context encoder | MLP `66 → 512 → 256 → 256`, each layer `Linear → LayerNorm → GELU`; projection head `Linear → LayerNorm` to 64. The 256-dim layer is the representation; the 64-dim projection is used only in pre-training. |
| Target encoder | Same shape, initialised from the context encoder, no gradient; updated after every step as an exponential moving average of the context encoder (decay 0.996). Receives the whole unmasked record. |
| Predictor | Input is the 64-dim context projection concatenated with the binary mask (130 dims); `LayerNorm → Linear → GELU` blocks of 256, 256, then `LayerNorm → Linear → LayerNorm` to 64. |
| Masker | Hides between 11 and 22 of the 66 inputs per record and replaces them with −2.0. Inputs whose absolute correlation reaches 0.9 are grouped and each group is hidden together with probability 0.25, inside the per-record budget. Inputs that take one value on most records are hidden less often. |
| Objective | `1 − cos(prediction, target)` on normalised vectors, plus 0.1 × a spread term (squared norm of the batch mean of the normalised context projections). |

### 3.5 Downstream classifiers

The context encoder is frozen and maps every record to its 256-dim representation. Four classifiers
are fitted on top (`utils.get_models`), the same four on the 66 raw inputs in the raw arm
(`baseline/baseline.py`):

| Classifier | Settings |
|---|---|
| LogisticRegression | `max_iter=5000`, `class_weight='balanced'` |
| DecisionTreeClassifier | `class_weight='balanced'` |
| RandomForestClassifier | `criterion='entropy'`, `class_weight='balanced'` |
| XGBClassifier | 100 trees, depth 6, learning rate 0.1, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight = n_neg / n_pos` of the training portion |

All are seeded with `3407`. Decisions use a threshold of 0.5.

### 3.6 Metrics

Accuracy, precision, recall and F1 at threshold 0.5, ROC-AUC and PR-AUC. The two arms are compared on
one and the same test set by F1; comparisons across samples, whose class balances differ, use only
the threshold-free ROC-AUC and PR-AUC. Degradation is the in-domain ROC-AUC minus the cross-year
ROC-AUC of the same classifier.

---

## 4. Pre-training configuration

`jepa/pre_train/jepa_config.py` — the same values for all three years.

| | Setting | Value |
|---|---|---|
| Encoder | hidden widths | 512, 256, 256 |
| | projection dimension | 64 |
| | representation dimension | 256 |
| Predictor | hidden widths | 256, 256 |
| | input dimension | 130 |
| Masker | hidden features per row | 11 to 22 |
| | stand-in value | −2.0 |
| | group masking rate | 0.25 |
| | correlation threshold | 0.9 |
| Objective | spread weight | 0.1 |
| | EMA decay | 0.996 |
| Optimizer | AdamW learning rate | 1e-4 |
| | weight decay (not on biases / norms) | 1e-4 |
| | gradient clipping | 1.0 |
| | warmup fraction, then cosine decay | 0.02 |
| Training | epochs | 200 |
| | batch size | 1024 |
| | seed | 3407 |

Mixed precision is used when CUDA is available.

---

## 5. Repository layout

```
main.py                    entry point: --year_name {2011,2016,2021} --stage {all,pre-train,down-stream}
utils.py                   logging, plots, CSV writer, the four classifiers
requirements.txt           pinned dependencies
runs/
  run_all.py               pre-train + down-stream, all three years
  run_pt.py                pre-train, all three years
  run_ds.py                down-stream, all three years (needs the checkpoints)
  run_bl.py                raw-feature arm, all three years
baseline/
  baseline.py              raw-feature arm: 4 classifiers × 9 pairs
jepa/
  manager.py               configuration, data, pre-train and down-stream stages
  preprocessors/           grouped scaling, cleaning, one-hot, label binarisation
  components/
    loader.py              parquet → stratified split → preprocessing → DataLoaders
    encoder.py             JEPAEncoder   66 → 512 → 256 → 256 (repr) → 64 (proj)
    predictor.py           JEPAPredictor 130 → 256 → 256 → 64
    masker.py              budgeted, weighted, correlation-grouped masking
    updater.py             EMA target update
    classhead.py           ShallowHead — wrapper over the four classifiers
  pre_train/               TrainConfig, JEPAModel, pre-training loop
  down_stream/             frozen-encoder classifier and fitting
  test/                    evaluation, metrics, plots
```

---

## 6. Running

Requirements: **Python ≥ 3.12** and Linux x86_64 — `requirements.txt` pins the Linux CUDA wheels of
PyTorch. A CUDA GPU is used when available.

```
pip install -r requirements.txt
```

All commands are run from the repository root, with the data in place (§2).

| Command | What it does |
|---|---|
| `python runs/run_all.py` | pre-train and down-stream for 2011, 2016, 2021 |
| `python runs/run_pt.py` | pre-train only, all three years |
| `python runs/run_ds.py` | down-stream only, all three years, from existing checkpoints |
| `python runs/run_bl.py` | raw-feature arm, all three years |
| `python main.py --year_name 2021 --stage all` | one year, both stages |

`main.py` options: `--year_name` (required), `--stage` (`all`, `pre-train`, `down-stream`),
`--embed_dim`, `--num_epochs`, `--batch_size`, `--lr`, `--weight_decay`, `--spread_weight`,
`--ema_decay_end`. The defaults are the configuration of §4.

### Outputs

| Path | Content |
|---|---|
| `out/checkpoints/jepa_checkpoint_{year}.pt` | encoders, predictor, fitted preprocessor, mask groups, loss curves, configuration |
| `out/losses/jepa_{total,predict,spread}_losses_{timestamp}.npy` | per-epoch pre-training losses |
| `out/metrics/{year}.csv` | representation arm: one row per test year and classifier — accuracy, precision, recall, F1, ROC-AUC, PR-AUC |
| `out/metrics/{bar,roc,pr,cm}_{train}_{test}.png` | metric bars, ROC and PR curves, confusion matrices |
| `out/metrics/jepa_{year}_{total,predict,spread}.png` | pre-training loss curves |
| `out/metrics/{year}_{Model}.joblib` | fitted classifiers |
| `out/baseline/{year}.csv` and plots | raw-feature arm, same layout |
| `log.txt` | run log |

---

## 7. Limitations

- Every configuration was run once, under a single seed; differences of a few thousandths carry no
  weight.
- The data is three samples from one measurement point on one backbone link.
- The encoder is a multilayer perceptron that pools a record into a single vector; a transformer
  over per-feature tokens is not covered.
- The preprocessing groups were chosen by analysing these three samples and are not a general
  recipe.
- The 2011 sample is concentrated on three days of its month (74.9 % of its records) and is scored
  below chance by every model in both arms.

---

## 8. Citation

```bibtex
@mastersthesis{anvarov2026jepa,
  author = {Bekhzod Anvarov},
  title  = {JEPA Representation Learning for Intrusion Detection on Real-World Drifting Network Traffic},
  school = {Politecnico di Torino},
  year   = {2026},
  url    = {https://webthesis.biblio.polito.it/42500/}
}
```

The data comes from:

```bibtex
@inproceedings{schraven2026mawiflow,
  author    = {Joshua Schraven and Alexander Windmann and Oliver Niggemann},
  title     = {MAWIFlow Benchmark: Realistic Flow-Based Evaluation for Network Intrusion Detection},
  booktitle = {Proceedings of the 12th International Conference on Information Systems Security and Privacy (ICISSP)},
  year      = {2026},
  pages     = {549--556},
  doi       = {10.5220/0014463900004061}
}
```

## License

MIT — see [LICENSE](LICENSE). The MAWIFlow data is distributed under its own terms.
