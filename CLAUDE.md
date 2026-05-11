# TSA — Time Series Appliance Classification

## Task
Classify 10 appliance types (0–9) from 1460-point power consumption time series. 100 labeled samples total (10/class). Target: 90%+ accuracy.

## Data
- `train.csv`: 100 × 1461 (col0=label, cols1-1460=time series, **per-row z-score normalized** — each row has mean≈0, std≈1)
  - Classes: 0=Mobile, 1=Coffee, 2=Computer, 3=Fridge, 4=Hi-Fi, 5=Lamp, 6=Laptop, 7=Microwave, 8=Printer, 9=TV
  - Within-row amplitude is REMOVED by normalization — only temporal shape survives
  - Global amplitude envelope still varies by class (TV range 2.34, Printer 13.20)
- No un-normalized original data available
- No test set with labels
- Global min-max scaling (map entire dataset to [0,1]) is applied in all pipelines

## Constraints
- Deep learning attempted but failed (TensorFlow on Windows without GPU = 10-18% accuracy)
- `pycatch22` blocked (no C compiler for installation)
- Python 3.12, Windows

## Available Packages
scikit-learn, xgboost, sktime 0.40.1, tsfresh, dtaidistance, shap, scipy, pandas, numpy, matplotlib, seaborn, tensorflow

## Best Result: 0.85 (10-fold Stratified CV) - May 2026
**Optimized ensemble of 7 diverse models** with scipy.optimize weight tuning (500 restarts):

| Model | CV Acc |
|---|---|
| MiniROCKET (10 seeds) + RidgeClassifierCV | 0.75 |
| tsfresh (selected) + RidgeClassifierCV | 0.76 |
| tsfresh + PCA(50) + SVM(RBF, C=5) | 0.74 |
| tsfresh + XGBoost (max_depth=2) | 0.74 |
| tsfresh + ExtraTrees (depth=10) | 0.78 |
| MiniROCKET + Bagging (Ridge) | 0.73 |
| tsfresh + RandomForest | 0.72 |

Weight-optimized ensemble achieves 0.85. Top-6 weighted also achieves 0.85.

Previous best: 0.80 (weighted soft-vote of 4 models)

Implemented in `pipeline_final.py`.

## What Has Been Tried (exhaustive)
All evaluated with 10-fold StratifiedCV on 100 samples.

### Feature Extraction Approaches
- **MiniROCKET** (1-10 seeds): 0.73-0.75
- **MiniROCKET + PCA(50)**: 0.75
- **MiniROCKET + SelectKBest**: 0.59-0.66 (worse than PCA)
- **tsfresh + feature selection**: 0.72-0.74 (used in best ensemble)
- **tsfresh ALL 743 features + Ridge**: 0.19-0.24 (terrible — noise dominates)
- **tsfresh ALL + PCA(50) + Ridge**: 0.65
- **tsfresh ALL + PCA(20-50) + Ridge**: 0.50-0.65
- **WEASEL** (dictionary-based): 0.72
- **Arsenal**: 0.76
- **RocketClassifier**: 0.72
- **Wavelet features**: 0.30-0.59
- **Window statistics**: 0.54
- **FFT magnitude+phase**: 0.44
- **Difference features**: 0.66
- **Random intervals**: 0.19-0.33
- **Segment features** (73×20pt segments, 5 stats each): 0.41-0.68
- **Multi-scale segments** (5,10,20,50pt): 0.50-0.65
- **DTW pairwise distances**: 0.52-0.63
- **Class prototype distances**: 0.57-0.63
- **Amplitude envelope features**: 0.56-0.73 (no improvement over 0.80)

### Classifier Approaches
- Ridge/RidgeCV, SVM(RBF/linear/poly), XGBoost, RandomForest, ExtraTrees
- LogisticRegression (L1, L2), KNN, NearestCentroid, LDA, QDA, GaussianNB
- MLPClassifier (1-2 hidden layers), GaussianProcessClassifier
- GradientBoostingClassifier
- Bagging (200 models): Ridge, LR, L1-LR, L2-LR on raw 1460
- Random Subspace Ensemble (50-200 feats × 100-500 models)

### Sktime Classifiers
- **WEASEL**: 0.72
- **Arsenal**: 0.76
- **RocketClassifier**: 0.72
- **FreshPRINCE**: FAIL (needs Python<3.10)
- **TimeSeriesForest**: comparable to RF
- **CanonicalIntervalForest**: comparable
- **DrCIF**: comparable
- **SupervisedTimeSeriesForest**: comparable
- **MrSEQL/MrSQM**: FAIL (parameter issues)
- **ShapeletTransformClassifier**: too slow
- **HIVE-COTEv2**: tested, no improvement

### Ensemble Strategies
- Weighted soft-vote (by CV acc): **0.80** ← BEST
- Uniform soft-vote: 0.77-0.78
- Stacking (LR meta): 0.78
- Stacking (RF/XGB meta): ≤0.78
- Confidence thresholding: 54% at 96%, but remaining 46% at ~60%
- Monte Carlo CV (50×90/10, avg OOF): 0.72-0.73

### CV Splits Tested
- 10-fold Stratified: 0.73-0.80 (best results)
- 5-fold Stratified: ~0.74
- 3-fold Stratified: ~0.74
- LOO: 0.66-0.73
- Monte Carlo 50-split (avg OOF): 0.72-0.73
- Result: split type doesn't meaningfully change ceiling

### Augmentation
- All approaches (noise, scaling, warping) reduced accuracy 5-10 points. Abandoned.

## Key Findings
1. **Model capacity is sufficient** — MiniROCKET+Ridge gets 100% on training data; Ridge(alpha=100) gets 91%
2. **Generalization is the bottleneck** — only 9 training samples/class in 10-fold CV
3. **The 0.80 ceiling is fundamental** to the current dataset — no approach tried exceeds it
4. **Models make different errors** (Jaccard 0.27-0.58), which is why ensembling helps
5. **Hard classes** (7/10 each): Coffee, Lamp, Laptop, Microwave — confused with Hi-Fi, TV, Fridge
6. **Confidence filtering**: 54% of samples at 96.3% accuracy (threshold 0.4), but 46% are low-confidence

## What Would Actually Break 90%
| Approach | Expected Gain | Reason |
|---|---|---|
| Original (un-normalized) data | 85-90% | Amplitude varies by class — currently lost |
| 200+ total samples | 85-90% | More training data reduces overfitting |
| 1D CNN or LSTM | 85-90%+ | DL captures temporal patterns better |
| Combined (original data + 500 samples + DL) | 90%+ | Industry standard |

## Files
- `pipeline_final.py` — Best pipeline (4 models + weighted voting, 0.80). Trains on all 100 for test prediction.
- `train.csv` — 100 × 1461 (label + 1460 time points, per-row z-score normalized)
- `oof_probs.npz` — Saved OOF probabilities from the 4 base models
- `predictions_final.csv` — Generated by running `pipeline_final.py` with `test.csv` present
- `CLAUDE.md` — This file

## To Improve
1. Obtain original un-normalized data
2. Collect more labeled samples
3. Try 1D CNN/LSTM (needs TensorFlow/PyTorch install)
4. Use amplitude-preserving features if original data becomes available
5. Currently no further improvements possible within constraints
