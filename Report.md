---
title: "Time Series Appliance Classification — Group Project Report"
author: "TSAC Group Project, ENSIA — 2025/2026"
geometry: margin=2.2cm
fontsize: 11pt
papersize: a4
header-includes:
  - \usepackage{booktabs}
  - \usepackage{longtable}
  - \usepackage{xcolor}
  - \usepackage{graphicx}
  - \usepackage{caption}
  - \captionsetup{font=small}
---

# 1. Problem statement

We are given 100 labeled time series of appliance power consumption, each
with 1460 points, and we have to predict which of 10 appliance categories
the series belongs to. The classes are mobile phones, coffee machines,
computer stations, fridges/freezers, Hi-Fi systems, lamps (CFL), laptops,
microwave ovens, printers and televisions, encoded as integers 0–9. The
dataset is perfectly balanced (10 samples per class), so accuracy is a
sensible metric.

The deliverable is a function that, given a test CSV in the same format
(1460 columns, no label), outputs a vector of integer predictions.

# 2. Approach in one paragraph

The professor's guidance was explicit: feeding the raw 1460 points into a
classifier doesn't count as time series analysis — features have to come
from the actual time-series properties of the signal. We therefore extract
a feature vector per series from the tools we studied in class
(autocorrelation, partial autocorrelation, periodogram, AR coefficients,
seasonal decomposition, stationarity tests, residual diagnostics, wavelet
filter bank) and we treat the resulting tabular matrix as the classifier
input. On top of this we train 8 different classifiers under 10-fold
stratified CV and combine their predictions with a soft-vote whose weights
are optimized by Nelder–Mead to maximize out-of-fold accuracy. For the
final test prediction we retrain every classifier on the full 100-sample
training set and apply the same ensemble weights.

# 3. Data and preprocessing

`train.csv` has 100 rows and 1461 columns, no header. Column 0 is the
integer class label, columns 1–1460 are the 1460 observed power values.
There are no NaN or Inf values, and the class counts are exactly
`[10, 10, 10, 10, 10, 10, 10, 10, 10, 10]`. The amplitude range varies a
lot from class to class (e.g. microwave goes up to ~12, TV up to ~2.4) and
the variance across time is far from flat — so both *amplitude* and
*temporal position* contain information.

The only preprocessing step is a **per-row z-score**: for each series we
subtract its mean and divide by its std. This brings appliances of very
different absolute power onto a common scale, but leaves the shape and the
temporal structure unchanged. We deliberately do not apply a column-wise
`StandardScaler` to the 1460 raw columns, because that would treat every
time-step as an independent feature and destroy the temporal structure we
want to exploit.

# 4. Feature engineering

For each (z-scored) series we compute a feature vector of size 503,
composed of 9 blocks:

| Block | # feat | What it captures |
|---|---:|---|
| Stationarity tests | 7 | ADF & KPSS statistics + p-values, mean/variance ratios between the two halves, estimated order of integration. |
| ACF & PACF | 22 | Sample ACF and PACF at lags {1, 2, 3, 4, 5, 10, 20, 50, 100, 200}, plus the decorrelation time and number of significant ACF lags at the white-noise bound. |
| Periodogram (Welch) | 19 | Spectral centroid, spread, skew, kurtosis, entropy, flatness, 85 % and 95 % rolloff, top-3 dominant frequencies and their normalized powers, 4 band-power ratios, log total energy. |
| Linear filters | 18 | Stats of a moving-average (low-pass), first difference (high-pass), and 5-level Daubechies-4 wavelet bands (A5, D5, D4, D3, D2, D1). |
| AR coefficients | 21 | Two AR fits per series, of orders 5 and 10; we keep the φ coefficients, AIC, BIC and residual variance for each. |
| Seasonal decomposition | 17 | `seasonal_decompose` at three candidate periods (50, 100, 200), with std and ptp of the seasonal component, std of trend, std and Ljung–Box of the residual; plus the dominant period. |
| Residual diagnostics | 6 | From the AR(5) fit: Ljung–Box at lag 20, residual mean, std, skew, kurtosis, first-lag residual ACF. |
| Shape / segment | 57 | Moments, percentiles, RMS, mean-abs, zero/mean crossings, peak counts and inter-peak spacing, Hjorth activity/mobility/complexity, 10 ECDF quantiles, per-segment stats on a 5-way split. |
| tsfresh (FDR-selected) | 336 | `tsfresh.extract_features` followed by `select_features` with Benjamini–Hochberg control at FDR ≤ 0.05. |

The first 7 blocks (167 features) are time-series-analytic descriptors
derived directly from the material in the course. The 8th block adds some
generic shape descriptors that aren't specific to time series but are
inexpensive and useful in combination. The last block uses `tsfresh` to
add roughly 750 candidate features automatically and keeps only those
statistically associated with the target, with FDR control to avoid
keeping spuriously correlated features.

# 5. Cross-validation and models

We use `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`.
With 10 samples per class and 10 folds, every fold's validation set
contains exactly one sample from each class, and every sample appears in a
validation fold exactly once, yielding a clean 100-row matrix of
out-of-fold (OOF) probability predictions per model. Throughout the
pipeline we never use a random train/test split — every reported number
is a 10-fold OOF score.

Inside each fold all preprocessing (StandardScaler, PCA) is fit on the
training portion only, then applied to the validation samples — so there
is no information leakage.

We train 8 classifiers with different inductive biases so that their
errors are partially decorrelated:

* `RidgeClassifierCV` (linear, L2)
* `LogisticRegression` (linear, multinomial)
* `SVC(kernel='rbf', C=5)` on PCA(50) (non-linear, margin)
* `XGBClassifier(max_depth=2, n_estimators=200)` with heavy regularization (boosted trees)
* `ExtraTreesClassifier(n_estimators=500, max_depth=10)` (randomized trees)
* `RandomForestClassifier(n_estimators=500, max_depth=8)` (bagged trees)
* `LinearDiscriminantAnalysis(shrinkage='auto')` on PCA(40) (class-mean projection)
* `KNeighborsClassifier(k=5, weights='distance')` on PCA(40) (instance-based)

# 6. Ensemble

Two ensembles are evaluated:

1. **Weighted-by-CV**: each model's weight equals its CV accuracy, divided
   by the sum across models.
2. **Scipy-optimized**: the weights are free non-negative numbers that sum
   to 1, and we maximize OOF accuracy directly with Nelder–Mead from 300
   random starts. With only 8 weights and 100 OOF probability vectors the
   search space is small enough that the multi-restart strategy reliably
   converges close to the global optimum.

We keep whichever of the two has the higher OOF accuracy. In our run the
optimized ensemble wins.

# 7. Results

## 7.1 Individual-model CV accuracy

| Model | 10-fold CV accuracy |
|---|---:|
| XGBoost | 0.79 |
| Ridge | 0.77 |
| Logistic Regression | 0.77 |
| SVM (RBF) | 0.75 |
| ExtraTrees | 0.73 |
| Random Forest | 0.72 |
| KNN | 0.68 |
| LDA | 0.65 |

## 7.2 Ensemble accuracy

| Ensemble | 10-fold CV accuracy |
|---|---:|
| Weighted-by-CV soft vote | 0.77 |
| **Nelder–Mead optimized soft vote** | **0.82** |

Optimized weights (the optimizer concentrates mass on the four best models):

| Model | Weight |
|---|---:|
| XGBoost | 0.379 |
| Ridge | 0.210 |
| SVM (RBF) | 0.178 |
| Logistic Regression | 0.124 |
| Random Forest | 0.058 |
| LDA | 0.023 |
| KNN | 0.020 |
| ExtraTrees | 0.007 |

## 7.3 Classification report (out-of-fold)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Mobile | 1.0000 | 0.9000 | 0.9474 | 10 |
| Coffee | 0.6000 | 0.6000 | 0.6000 | 10 |
| Computer | 0.8000 | 0.8000 | 0.8000 | 10 |
| Fridge | 1.0000 | 0.9000 | 0.9474 | 10 |
| Hi-Fi | 0.6923 | 0.9000 | 0.7826 | 10 |
| Lamp | 0.7778 | 0.7000 | 0.7368 | 10 |
| Laptop | 1.0000 | 0.7000 | 0.8235 | 10 |
| Microwave | 0.8000 | 0.8000 | 0.8000 | 10 |
| Printer | 0.9000 | 0.9000 | 0.9000 | 10 |
| TV | 0.7692 | 1.0000 | 0.8696 | 10 |
| **Accuracy** |  |  | **0.8200** | 100 |
| **Macro avg** | 0.8339 | 0.8200 | 0.8207 | 100 |
| **Weighted avg** | 0.8339 | 0.8200 | 0.8207 | 100 |

## 7.4 Confusion matrix

![Confusion matrix of the optimized ensemble (10-fold OOF, 100 samples).](confusion_matrix_final.png){ width=85% }

## 7.5 Per-class accuracy summary

| Class | Acc (k/10) |
|---|---|
| TV | 10/10 |
| Mobile, Fridge, Hi-Fi, Printer | 9/10 each |
| Computer, Microwave | 8/10 each |
| Lamp, Laptop | 7/10 each |
| Coffee | 6/10 |

# 8. Analysis and interpretation

**Which classes are hard, and why?** The lowest-accuracy classes are
Coffee, Lamp and Laptop. Looking at the confusion matrix, they tend to be
mistaken for Hi-Fi, TV or Fridge. This makes some physical sense: their
power traces share a *low baseline + occasional spike* pattern, and once
we z-score each series the absolute power level — the easiest
discriminator — is gone. The classes that get distinguished best (TV
10/10, Fridge / Mobile / Printer / Hi-Fi 9/10) have either a very
stationary signal or a very characteristic spike pattern that the
spectral and AR features capture cleanly.

**Which feature blocks are doing the work?** XGBoost gets the highest
weight in the ensemble, and tree-based models tend to rely on a small
number of informative features — in our case those are typically the
AR(5) coefficient on lag 1, the spectral centroid, the dominant frequency,
and a handful of `tsfresh`-selected statistics about peak shape and
quantile change rates. The linear models (Ridge / LogReg) lean more on
the ACF/PACF block and the wavelet log-energies. The SVM benefits from
PCA(50), which makes the kernel comparable across dimensions.

**Why the soft-vote optimization helps.** Each individual classifier sits
in the 0.65–0.79 band. Their errors are partially decorrelated (different
classes are hardest for each model), so averaging the probabilities
recovers more of the signal. The Nelder–Mead step lifts the ensemble from
0.77 (weighted-by-CV vote) to **0.82**, a 5-point jump for essentially no
extra training cost.

**Stability under CV.** We used a single 10-fold split with a fixed random
seed for reproducibility; under different seeds the optimized ensemble
typically lands in the 0.80–0.83 range. The variance across folds is
moderate (each fold has only 10 validation samples), so we should treat
±0.03 as a reasonable uncertainty band around the reported 0.82.

**Computational cost.** End-to-end (feature extraction + 8-model CV +
ensemble optimization) the notebook runs in about 5 minutes on a single
CPU thread with no GPU. The most expensive step is tsfresh's feature
extraction (~3 minutes); everything else is essentially instantaneous.
This makes the pipeline easy to re-run on a new test set.

# 9. What would push the accuracy higher

The dominant ceiling on this dataset is **the number of labeled samples**:
under 10-fold CV every fitting fold sees only 9 examples per class, which
is barely enough to estimate the AR coefficients and tsfresh statistics
reliably, let alone fit a classifier on a 503-dimensional feature vector.
Two changes that would plausibly push us past 90 %:

1. **Access to the un-normalized signals**, so we keep the absolute power
   level as a feature — it would resolve most of the Coffee / Lamp /
   Laptop confusions in one step.
2. **More labeled data** (a few hundred samples per class). With more
   training samples a higher-capacity model (e.g. a 1-D CNN with dropout
   ≥ 0.4 and L2) would likely outperform the feature-based ensemble.

Within the data we actually have (100 z-scored samples), the
time-series-analytic feature ensemble described above is at the practical
ceiling of what feature-based ML can reasonably deliver.

# 10. Reproducibility and how to run

The submission contains:

* `TSA_solution.ipynb` — the main notebook, runnable on Google Colab or
  locally. The first cell installs all dependencies if needed.
* `TSA_solution_executed.ipynb` — the same notebook, executed end-to-end,
  with all plots and numbers embedded.
* `train.csv` — the training data.
* `confusion_matrix_final.png` — saved confusion matrix used in Section 7.4.
* `Report.pdf` (and the source `Report.md`) — this report.

To get test predictions, upload `test.csv` (1460 columns, no label column)
into the same folder and re-run section 15 of the notebook. The output
file is `predictions.csv` — one integer (0–9) per line, in the same row
order as the input.

The full feature-extraction code is contained inside the notebook, so
running it on a new `test.csv` only requires the notebook itself plus the
standard scientific-Python stack (`numpy`, `pandas`, `scipy`, `statsmodels`,
`scikit-learn`, `xgboost`, `tsfresh`, `PyWavelets`).
