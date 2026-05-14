"""
TSA Group Project — Final pipeline.

Approach
--------
We treat appliance classification as a tabular-ML problem driven by
*feature extraction* from each 1460-point time series (the approach the
instructor recommends), rather than feeding raw samples to a classifier.

The pipeline:

  1. Loads `train.csv` (100 rows × 1461 cols, col 0 = label 0–9)
  2. Per-row z-score normalizes the series (preserves temporal shape)
  3. Extracts two complementary feature families:
        - Hand-crafted statistical / spectral / wavelet features (~75)
        - tsfresh comprehensive features, FDR-selected at 0.05
  4. Combines them into a single feature table
  5. Trains six diverse classifiers under 10-fold StratifiedKFold:
        Ridge, SVM(RBF), Logistic Regression(L2),
        XGBoost, ExtraTrees, Random Forest
     -- each on the scaled (and, for SVM/LR, PCA-50 reduced) feature set
  6. Optimizes a soft-vote ensemble by direct accuracy maximization
     (Nelder-Mead from many random starts, scipy.optimize.minimize)
  7. Reports 10-fold CV accuracy, per-class accuracy, confusion matrix
  8. If `test.csv` is present in the working directory: refits every model
     on the full 100-sample training set and writes `predictions.csv`.

Run
---
    python pipeline_final.py

Output artifacts
----------------
    confusion_matrix_final.png     — confusion matrix of the best ensemble
    cv_summary.csv                 — per-model CV accuracy + ensemble weights
    predictions.csv                — class predictions for test.csv (if present)
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import xgboost as xgb

from scipy.optimize import minimize

from feature_extraction import (
    extract_handcrafted_features, extract_tsfresh_features,
)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
CLASS_NAMES = [
    "Mobile", "Coffee", "Computer", "Fridge", "Hi-Fi",
    "Lamp", "Laptop", "Microwave", "Printer", "TV",
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def softmax_from_decision(d):
    """Convert RidgeClassifier decision_function output to row-softmax probs."""
    e = np.exp(d - np.max(d, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def per_row_zscore(X_raw):
    """Per-row z-score; preserve temporal shape, remove amplitude offset."""
    m = X_raw.mean(axis=1, keepdims=True)
    s = X_raw.std(axis=1, keepdims=True)
    s[s == 0] = 1
    return (X_raw - m) / s


# --------------------------------------------------------------------------
# Per-fold model trainers — each returns OOF prob row for the validation fold
# --------------------------------------------------------------------------
def fit_ridge(X_tr, y_tr, X_va):
    sc = StandardScaler()
    m = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    m.fit(sc.fit_transform(X_tr), y_tr)
    return softmax_from_decision(m.decision_function(sc.transform(X_va)))


def fit_logreg(X_tr, y_tr, X_va):
    sc = StandardScaler()
    m = LogisticRegression(
        C=1.0, max_iter=2000, multi_class="multinomial",
        solver="lbfgs", random_state=SEED,
    )
    m.fit(sc.fit_transform(X_tr), y_tr)
    return m.predict_proba(sc.transform(X_va))


def fit_svm(X_tr, y_tr, X_va):
    sc = StandardScaler()
    pca = PCA(n_components=min(50, X_tr.shape[1]), random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(X_tr))
    Xv = pca.transform(sc.transform(X_va))
    m = SVC(kernel="rbf", C=5, gamma="scale",
            probability=True, random_state=SEED)
    m.fit(Xt, y_tr)
    return m.predict_proba(Xv)


def fit_xgb(X_tr, y_tr, X_va):
    sc = StandardScaler()
    m = xgb.XGBClassifier(
        n_estimators=200, max_depth=2, learning_rate=0.05,
        subsample=0.6, colsample_bytree=0.5,
        reg_alpha=1.0, reg_lambda=2.0,
        eval_metric="mlogloss", random_state=SEED, n_jobs=-1,
    )
    m.fit(sc.fit_transform(X_tr), y_tr, verbose=False)
    return m.predict_proba(sc.transform(X_va))


def fit_extra_trees(X_tr, y_tr, X_va):
    sc = StandardScaler()
    m = ExtraTreesClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1,
    )
    m.fit(sc.fit_transform(X_tr), y_tr)
    return m.predict_proba(sc.transform(X_va))


def fit_random_forest(X_tr, y_tr, X_va):
    sc = StandardScaler()
    m = RandomForestClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1,
    )
    m.fit(sc.fit_transform(X_tr), y_tr)
    return m.predict_proba(sc.transform(X_va))


def fit_lda(X_tr, y_tr, X_va):
    """LDA on PCA-reduced features — strong on small balanced datasets."""
    sc = StandardScaler()
    pca = PCA(n_components=min(40, X_tr.shape[1] - 1, X_tr.shape[0] - 1),
              random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(X_tr))
    Xv = pca.transform(sc.transform(X_va))
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    m.fit(Xt, y_tr)
    return m.predict_proba(Xv)


def fit_knn(X_tr, y_tr, X_va):
    """KNN on PCA-reduced features — different inductive bias from trees/linear."""
    sc = StandardScaler()
    pca = PCA(n_components=min(40, X_tr.shape[1] - 1, X_tr.shape[0] - 1),
              random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(X_tr))
    Xv = pca.transform(sc.transform(X_va))
    m = KNeighborsClassifier(n_neighbors=5, weights="distance", metric="minkowski")
    m.fit(Xt, y_tr)
    return m.predict_proba(Xv)


MODEL_TABLE = [
    ("Ridge",      fit_ridge),
    ("LogReg",     fit_logreg),
    ("SVM_RBF",    fit_svm),
    ("XGBoost",    fit_xgb),
    ("ExtraTrees", fit_extra_trees),
    ("RandForest", fit_random_forest),
    ("LDA",        fit_lda),
    ("KNN",        fit_knn),
]


# --------------------------------------------------------------------------
# Cross-validation harness
# --------------------------------------------------------------------------
def cv_evaluate(X, y, n_splits=10):
    """
    Run 10-fold StratifiedKFold on every model in MODEL_TABLE.

    Returns
    -------
    probs : dict[str, (n_samples, n_classes) ndarray]   OOF probabilities
    accs  : dict[str, float]                            OOF accuracy
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    n_classes = len(np.unique(y))
    probs, accs = {}, {}
    for name, fn in MODEL_TABLE:
        oof = np.zeros((len(y), n_classes))
        t0 = time.time()
        for tr, va in skf.split(X, y):
            oof[va] = fn(X[tr], y[tr], X[va])
        acc = accuracy_score(y, np.argmax(oof, axis=1))
        probs[name] = oof
        accs[name] = acc
        print(f"  {name:11s}  CV={acc:.4f}   ({time.time()-t0:5.1f}s)", flush=True)
    return probs, accs


# --------------------------------------------------------------------------
# Ensemble weight optimization
# --------------------------------------------------------------------------
def optimize_weights(probs, y, n_restarts=400, seed=SEED):
    """Find non-negative simplex weights that maximize OOF accuracy."""
    names = list(probs.keys())
    P = np.stack([probs[n] for n in names], axis=0)  # (M, N, C)

    def neg_acc(w):
        w = np.abs(w)
        w = w / (w.sum() + 1e-12)
        combo = np.tensordot(w, P, axes=([0], [0]))
        return -accuracy_score(y, np.argmax(combo, axis=1))

    rng = np.random.RandomState(seed)
    best_acc, best_w = -1.0, None
    for _ in range(n_restarts):
        x0 = rng.rand(len(names))
        res = minimize(neg_acc, x0, method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4})
        acc = -res.fun
        if acc > best_acc:
            best_acc = acc
            w = np.abs(res.x)
            best_w = w / (w.sum() + 1e-12)
    return names, best_w, best_acc


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print("=" * 70, flush=True)
    print("TSA — Feature-based ensemble pipeline", flush=True)
    print("=" * 70, flush=True)
    t_all = time.time()

    # ---- 1. Load + check ----------------------------------------------------
    df = pd.read_csv("train.csv", header=None)
    y = df[0].values.astype(int)
    X_raw = df.drop(columns=[0]).values.astype(float)
    assert X_raw.shape == (100, 1460), f"Unexpected shape: {X_raw.shape}"
    assert sorted(np.unique(y).tolist()) == list(range(10))
    counts = pd.Series(y).value_counts().sort_index().tolist()
    assert all(c == 10 for c in counts), f"Class imbalance: {counts}"

    n_nan = int(np.isnan(X_raw).sum())
    n_inf = int(np.isinf(X_raw).sum())
    if n_nan or n_inf:
        col_mean = np.nanmean(np.where(np.isinf(X_raw), np.nan, X_raw), axis=0)
        nan_mask = ~np.isfinite(X_raw)
        X_raw[nan_mask] = np.take(col_mean, np.where(nan_mask)[1])
    print(f"Data: {X_raw.shape}, NaN={n_nan}, Inf={n_inf}", flush=True)

    # ---- 2. Per-row z-score normalize --------------------------------------
    X_norm = per_row_zscore(X_raw)

    # ---- 3. Feature extraction ---------------------------------------------
    print("\n[FEATS] Hand-crafted (time + freq + wavelet) ...", flush=True)
    t0 = time.time()
    hc_feats, hc_names = extract_handcrafted_features(X_norm)
    print(f"  {hc_feats.shape[1]} features   ({time.time()-t0:.1f}s)", flush=True)

    print("[FEATS] tsfresh comprehensive + FDR(0.05) selection ...", flush=True)
    t0 = time.time()
    ts_df = extract_tsfresh_features(X_norm, y, fdr_level=0.05, n_jobs=1)
    ts_feats = ts_df.values
    ts_names = ts_df.columns.tolist()
    print(f"  {ts_feats.shape[1]} features kept (from ~743)   "
          f"({time.time()-t0:.1f}s)", flush=True)

    # Combine both families into a single design matrix
    X_feat = np.hstack([hc_feats, ts_feats])
    feat_names = hc_names + ts_names
    X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[FEATS] Combined design matrix: {X_feat.shape}", flush=True)

    # ---- 4. Cross-validation ------------------------------------------------
    print("\n[CV] 10-fold StratifiedKFold, 6 classifiers", flush=True)
    probs, accs = cv_evaluate(X_feat, y, n_splits=10)

    print("\nIndividual model CV:")
    for n, a in sorted(accs.items(), key=lambda x: -x[1]):
        print(f"  {n:11s} {a:.4f}", flush=True)

    # ---- 5. Ensemble: weighted by CV accuracy ------------------------------
    w_cv_sum = sum(accs.values())
    cv_w_probs = sum(accs[n] * probs[n] for n in accs) / w_cv_sum
    cv_w_preds = np.argmax(cv_w_probs, axis=1)
    cv_w_acc = accuracy_score(y, cv_w_preds)

    # ---- 6. Ensemble: scipy weight-optimized -------------------------------
    print("\n[ENSEMBLE] Nelder-Mead weight optimization "
          "(400 random restarts) ...", flush=True)
    t0 = time.time()
    names, opt_w, opt_acc = optimize_weights(probs, y, n_restarts=400)
    print(f"  done in {time.time()-t0:.1f}s", flush=True)
    P = np.stack([probs[n] for n in names], axis=0)
    opt_probs = np.tensordot(opt_w, P, axes=([0], [0]))
    opt_preds = np.argmax(opt_probs, axis=1)

    # ---- 7. Pick the best of {weighted-by-CV, scipy-optimized} -------------
    candidates = [
        ("WeightedByCV", cv_w_acc, cv_w_preds, dict(zip(accs.keys(),
            [accs[k] / w_cv_sum for k in accs]))),
        ("ScipyOptimized", opt_acc, opt_preds, dict(zip(names, opt_w))),
    ]
    best_name, best_acc, best_preds, best_weights = max(
        candidates, key=lambda c: c[1]
    )

    print("\n" + "=" * 70, flush=True)
    print(f"BEST: {best_name}   CV accuracy = {best_acc:.4f}", flush=True)
    print("=" * 70, flush=True)
    print("Weights:")
    for k, w in sorted(best_weights.items(), key=lambda x: -x[1]):
        print(f"  {k:11s} {w:.3f}", flush=True)

    # ---- 8. Save artifacts -------------------------------------------------
    pd.DataFrame(
        sorted(accs.items(), key=lambda x: -x[1]) +
        [("Ensemble_" + best_name, best_acc)],
        columns=["model", "cv_accuracy"],
    ).to_csv("cv_summary.csv", index=False)

    cm = confusion_matrix(y, best_preds)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"{best_name} ensemble — 10-fold CV acc {best_acc:.4f}")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("confusion_matrix_final.png", dpi=150)
    plt.close()

    print("\nClassification report:")
    print(classification_report(y, best_preds,
                                target_names=CLASS_NAMES, digits=4), flush=True)

    print("Per-class accuracy:")
    for c in range(10):
        mask = y == c
        a = accuracy_score(y[mask], best_preds[mask])
        print(f"  {CLASS_NAMES[c]:10s}  {a:.2f} ({int(a*10)}/10)", flush=True)

    # ---- 9. Test prediction -----------------------------------------------
    test_path = "test.csv"
    if os.path.exists(test_path):
        print("\n" + "=" * 70, flush=True)
        print("[TEST] test.csv found — predicting", flush=True)
        print("=" * 70, flush=True)

        df_test = pd.read_csv(test_path, header=None)
        X_test_raw = df_test.values.astype(float)
        # If a label column happens to be present, drop it.
        if X_test_raw.shape[1] == 1461:
            X_test_raw = X_test_raw[:, 1:]
        assert X_test_raw.shape[1] == 1460, \
            f"Expected 1460 cols in test.csv, got {X_test_raw.shape[1]}"

        # Same per-row z-score (matches training)
        X_test_norm = per_row_zscore(X_test_raw)

        # Re-extract features using the *training* tsfresh column set
        print("[TEST] Feature extraction ...", flush=True)
        hc_test, _ = extract_handcrafted_features(X_test_norm)
        ts_test_all = extract_tsfresh_features(X_test_norm, y=None)
        # Align columns to training selection (missing → 0)
        for col in ts_names:
            if col not in ts_test_all.columns:
                ts_test_all[col] = 0.0
        ts_test = ts_test_all[ts_names].values
        X_test_feat = np.hstack([hc_test, ts_test])
        X_test_feat = np.nan_to_num(X_test_feat, nan=0.0,
                                    posinf=0.0, neginf=0.0)
        print(f"  test design matrix: {X_test_feat.shape}", flush=True)

        # Refit every model on the FULL training set, then predict test
        print("[TEST] Refitting models on all 100 samples ...", flush=True)
        test_probs = {}
        for name, fn in MODEL_TABLE:
            test_probs[name] = fn(X_feat, y, X_test_feat)
            print(f"  refit {name}", flush=True)

        # Apply the same ensemble weights
        weighted = np.zeros_like(test_probs[next(iter(test_probs))])
        if best_name == "WeightedByCV":
            w_sum = sum(accs.values())
            for n, p in test_probs.items():
                weighted += accs[n] * p
            weighted /= w_sum
        else:  # ScipyOptimized
            for n, w in best_weights.items():
                weighted += w * test_probs[n]

        test_preds = np.argmax(weighted, axis=1).astype(int)
        print(f"\nTest predictions ({len(test_preds)}):",
              test_preds.tolist(), flush=True)
        np.savetxt("predictions.csv", test_preds, fmt="%d")
        print("Saved predictions.csv", flush=True)
    else:
        print("\n[TEST] No test.csv in working dir — skipping prediction step.",
              flush=True)

    print(f"\nTotal runtime: {time.time()-t_all:.1f}s", flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        import multiprocessing as mp
        mp.freeze_support()
    main()
