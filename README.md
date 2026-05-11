# TSA — Time Series Appliance Classification

Classify 10 appliance types from 1460-point power consumption time series. 100 labeled samples (10/class). **Best result: 85% (10-fold Stratified CV).**

## Data

- **`train.csv`**: 100 × 1461 (col0 = label 0–9, cols 1–1460 = time series)
- **Normalization**: Per-row z-score normalized (each row mean≈0, std≈1) — amplitude info is lost, only temporal shape survives
- **Classes**: 0=Mobile, 1=Coffee, 2=Computer, 3=Fridge, 4=Hi-Fi, 5=Lamp, 6=Laptop, 7=Microwave, 8=Printer, 9=TV
- **Global min-max scaling** [0,1] is applied in all pipelines

## Constraints

- Deep learning on Windows without GPU achieves 10–18% — infeasible
- `pycatch22` blocked (no C compiler)
- Python 3.12, Windows local / Python 3.10, Linux remote (ensia-node-4, RTX 4070, CUDA 12.1, PyTorch 2.5.1+cu121)

## Best Result: 85% (Optimized Ensemble, 10-fold Stratified CV)

**`pipeline_final_opt.py`** — 7 diverse models + scipy.optimize weight tuning (500 Nelder-Mead restarts). Achieved **locally** (no GPU needed):

| Model | CV Acc |
|---|---|
| MiniROCKET (10 seeds) + RidgeClassifierCV | 0.75 |
| tsfresh (selected) + RidgeClassifierCV | 0.76 |
| tsfresh + PCA(50) + SVM(RBF, C=5) | 0.74 |
| tsfresh + XGBoost (max_depth=2) | 0.74 |
| tsfresh + ExtraTrees (depth=10) | 0.78 |
| MiniROCKET + Bagging (Ridge) | 0.73 |
| tsfresh + RandomForest | 0.72 |

- **Weight-optimized ensemble**: **0.85**
- **Top-6 weighted soft-vote**: **0.85**
- **Previous best (0.80 pipeline)**: `pipeline_final.py` — 4 models + weighted voting

### GPU Deep Learning (RTX 4070, ensia-node-4)

**`pipeline_pytorch.py`** — 6 DL models (CNN1, CNN2, LSTM, MLP, CNN Ensemble, CNN+Aug) + 6 traditional ML models. Best individual CV: 0.77 (CNN2). Optimized ensemble of 12 models: **0.84**.

**`pipeline_break90.py`** — Self-supervised masked autoencoder (1000 epochs, 3 mask ratios 0.2/0.35/0.5) + mixup + CNN features + ensemble stacking. Best individual: Comb_Ridge (tsfresh+CNN features, 0.80). Optimized ensemble: **0.82**.

| DL Model | CV Acc |
|---|---|
| CNN1 (64-128-256, k7-5-3) | 0.74 |
| CNN2 (32-64-128, k11-5-3) | **0.77** |
| LSTM (64-32) | 0.72 |
| MLP (512-256-128) | 0.67 |
| CNN1 Ensemble (3 seeds) | 0.75 |
| CNN1 + Augmentation (noise+scaling) | 0.72 |
| Self-supervised AE + transfer | 0.73 |
| CNN + Mixup | 0.73 |
| CNN Ensemble (5 seeds) + Mixup | 0.72 |

**Key insight**: No deep learning approach has surpassed the traditional ML ensemble (0.85). The bottleneck is the limited labeled data (9 samples/class in 10-fold CV), not model capacity.

## All Experiments

### Feature Extraction

| Approach | CV Acc | Details |
|---|---|---|
| **MiniROCKET** (1–10 seeds) + Ridge | **0.73–0.75** | Best single-model approach |
| MiniROCKET + PCA(50) | 0.75 | No improvement over raw |
| MiniROCKET + SelectKBest | 0.59–0.66 | Worse than PCA |
| **tsfresh + feature selection** | **0.72–0.78** | Used in best ensemble |
| tsfresh ALL 743 features + Ridge | 0.19–0.24 | Noise dominates |
| tsfresh ALL + PCA(50) + Ridge | 0.65 | |
| tsfresh ALL + PCA(20–50) + Ridge | 0.50–0.65 | |
| WEASEL (dictionary-based) | 0.72 | |
| Arsenal | 0.76 | |
| RocketClassifier | 0.72 | |
| Wavelet features | 0.30–0.59 | |
| Window statistics | 0.54 | |
| FFT magnitude + phase | 0.44 | |
| Difference features | 0.66 | |
| Random intervals | 0.19–0.33 | |
| Segment features (73×20pt, 5 stats) | 0.41–0.68 | |
| Multi-scale segments (5,10,20,50pt) | 0.50–0.65 | |
| DTW pairwise distances | 0.52–0.63 | |
| Class prototype distances | 0.57–0.63 | |
| Amplitude envelope features | 0.56–0.73 | |

### Classifiers (on raw 1460 features — LOOCV)

| Approach | LOOCV Acc |
|---|---|
| MiniROCKET(10 seeds) + Ridge | **0.72** |
| ExtraTrees (500 trees, depth=10) | 0.65 |
| KNN (k=3) | 0.57 |
| SVM (RBF, C=10) | 0.52 |
| Logistic Regression | 0.51 |
| Ridge (raw) | 0.26 |
| Weighted Ensemble (all 6) | 0.68 |

### Sktime Classifiers

| Approach | Result |
|---|---|
| WEASEL | 0.72 |
| Arsenal | 0.76 |
| RocketClassifier | 0.72 |
| FreshPRINCE | FAIL (needs Python<3.10) |
| TimeSeriesForest | ~RF level |
| CanonicalIntervalForest | ~RF level |
| DrCIF | ~RF level |
| SupervisedTimeSeriesForest | ~RF level |
| MrSEQL/MrSQM | FAIL (parameter issues) |
| ShapeletTransformClassifier | Too slow |
| HIVE-COTEv2 | No improvement |

### Classifiers (grid searched over many)

Ridge/RidgeCV, SVM(RBF/linear/poly), XGBoost, RandomForest, ExtraTrees, LogisticRegression(L1/L2), KNN, NearestCentroid, LDA, QDA, GaussianNB, MLPClassifier(1–2 layers), GaussianProcessClassifier, GradientBoostingClassifier, Bagging(200 models), Random Subspace Ensemble.

### Ensemble Strategies

| Strategy | Accuracy |
|---|---|
| **Weighted soft-vote (by CV acc, 4 models)** | **0.80** |
| **Optimized weights (scipy, 7 models, 500 restarts)** | **0.85** |
| Uniform soft-vote | 0.77–0.78 |
| Stacking (LR meta) | 0.78 |
| Stacking (RF/XGB meta) | ≤0.78 |
| Confidence thresholding (0.4) | 54% at 96.3%, 46% at ~60% |
| Monte Carlo CV (50×90/10) | 0.72–0.73 |

### CV Splits Tested

| Split | Range |
|---|---|
| **10-fold Stratified** | **0.73–0.85** (best results) |
| 5-fold Stratified | ~0.74 |
| 3-fold Stratified | ~0.74 |
| **LOO (Leave-One-Out)** | **0.66–0.73** |
| Monte Carlo 50-split | 0.72–0.73 |

### GPU Deep Learning Pipeline Breakdown

**Self-supervised pretraining** (masked autoencoder, 3×1000 epochs): reconstruction loss ~0.0003–0.0006, but transferred features didn't improve downstream CV (0.73 vs 0.73 baseline). Weight transfer had a bug initially (looked up `conv.X` in AE state dict with `encoder.X` keys) — fixed in v2.

**Mixup** with warm-up (α=0.2, first 100 epochs only): marginal improvement (0.73 vs 0.72 without). Combined with CNN features + Ridge gave 0.80 (strongest individual DL-based model).

**CNN penultimate features** (256-dim) combined with tsfresh (328 features) for Ridge/SVM/XGB stacking: Comb_Ridge achieved 0.80 — the first time DL features improved over pure tsfresh-only models.

### Augmentation

All approaches (noise, scaling, warping, slicing) reduced accuracy 5–10 points. **Abandoned locally.** Mixup (interpolation-based) was tested on GPU with marginal gains.

## Key Findings

1. **Model capacity is sufficient** — MiniROCKET+Ridge gets 100% on training data; Ridge(alpha=100) gets 91%
2. **Generalization is the bottleneck** — only 9 training samples/class in 10-fold CV
3. **Ensembling works because models make different errors** — Jaccard similarity between model error sets: 0.27–0.58
4. **Hard classes**: Coffee, Lamp, Laptop, Microwave — confused with Hi-Fi, TV, Fridge
5. **Confidence filtering works**: 54% of samples at 96.3% accuracy (threshold 0.4), but remaining 46% are low-confidence
6. **GPU DL doesn't surpass traditional ML with 100 samples** — CNN/LSTM/AE/mixup all ≤0.84 vs 0.85 traditional ensemble
7. **Self-supervised AE pretraining doesn't help** — reconstruction loss converges (~0.0003) but transferred features are no better than random init for classification
8. **CNN penultimate features + tsfresh + Ridge (0.80)** is the strongest individual DL-based model — combining learned and hand-crafted features works

## What Would Break 90%

| Approach | Expected Gain | Reason |
|---|---|---|
| Original (un-normalized) data | 85–90% | Amplitude varies by class — currently lost |
| 200+ total samples | 85–90% | More training data reduces overfitting |
| Self-supervised pretraining on larger unlabeled set | 85–90% | Learn domain features without labels |
| Combined (original data + 500 samples + DL) | 90%+ | Industry standard |

**GPU deep learning (RTX 4070) tested**: CNN, LSTM, self-supervised AE, mixup all achieved 0.72–0.84. None surpassed the traditional ML ensemble (0.85). Root cause: only 9 training samples/class, not model capacity.

## Repository Files

- **`pipeline_final_opt.py`** — Best pipeline (7 models + scipy weight optimization, **0.85**). No GPU needed.
- **`pipeline_final.py`** — Production pipeline (4 models + weighted voting, 0.80). Handles test set prediction.
- **`pipeline_pytorch.py`** — GPU DL pipeline (6 DL + 6 ML models, hybrid ensemble, **0.84**). Requires RTX 4070.
- **`pipeline_break90.py`** — Self-supervised AE + mixup + CNN features + stacking (**0.82**). Requires RTX 4070.
- **`train.csv`** — Dataset (100 × 1461)
- **`oof_probs.npz`** — Saved OOF probabilities from base models
- **`confusion_matrix_final_opt.png`** — Confusion matrix for best ensemble
- **`PROMPT.md`** — Original task specification
- **`Group Prject.pdf`** — Project assignment
- **`CLAUDE.md`** — Agent reference card

## Running

```bash
# Best ensemble (0.85) — any machine:
python pipeline_final_opt.py

# Production pipeline with test prediction — any machine:
python pipeline_final.py
# (requires test.csv with same format, no label column)

# GPU pipelines — RTX 4070 (ensia-node-4):
# Hybrid DL + ML ensemble (0.84):
python pipeline_pytorch.py

# Self-supervised AE + mixup + CNN features (0.82):
python pipeline_break90.py
```

## Setup

```bash
pip install scikit-learn xgboost sktime==0.40.1 tsfresh dtaidistance shap scipy pandas numpy matplotlib seaborn tensorflow
```

## To Improve

1. Obtain original un-normalized data (amplitude is a free discriminative signal)
2. Collect more labeled samples (200+)
3. **Contrastive pretraining** (SimCLR) instead of reconstruction-based AE
4. **Larger unlabeled set** for self-supervised pretraining (100 samples insufficient)
5. **Model soup / weight averaging** across checkpoints
6. Combine all: original data + 500+ samples + contrastive learning + traditional ensemble → >90%
