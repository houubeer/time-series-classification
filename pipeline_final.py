import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import RidgeClassifierCV
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sktime.transformations.panel.rocket import MiniRocket
from sklearn.linear_model import LogisticRegression
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
import warnings, os, sys, time

warnings.filterwarnings('ignore')
np.random.seed(42)

if __name__ == '__main__':
    if sys.platform == 'win32':
        import multiprocessing as mp
        mp.freeze_support()

    print("=" * 60, flush=True)
    print("FINAL PIPELINE — Multi-MiniROCKET + SVM/tsfresh + Ensemble", flush=True)
    print("=" * 60, flush=True)
    t_all = time.time()

    # ========== DATA ==========
    df = pd.read_csv('train.csv', header=None)
    y = df[0].values.astype(int)
    X_raw = df.drop(columns=[0]).values.astype(float)

    # Data is pre-normalized per-row, but apply global min-max to bound values
    # This helps models like Ridge which expect comparable feature scales
    X = (X_raw - X_raw.min()) / (X_raw.max() - X_raw.min() + 1e-8)
    X_3d = X.reshape(100, 1, 1460)

    print(f"Data: {X.shape}, classes: {np.unique(y)}", flush=True)
    class_names = ['Mobile', 'Coffee', 'Computer', 'Fridge', 'Hi-Fi',
                   'Lamp', 'Laptop', 'Microwave', 'Printer', 'TV']

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # ========== MODEL 1: Multi-MiniROCKET Ensemble ==========
    print("\n--- Model 1: Multi-MiniROCKET + Ridge (ensembled seeds) ---", flush=True)
    # Use 5 MiniROCKET transforms with different seeds, concatenate features
    # This approximates Arsenal but runs in seconds instead of minutes

    mm_preds = np.zeros(100, dtype=int)
    mm_probs = np.zeros((100, 10))
    mm_scores = []
    n_rockets = 10

    for fold, (tr, va) in enumerate(skf.split(X_3d, y)):
        t0 = time.time()
        # Fit multiple MiniROCKETs with different seeds
        all_train_feats = []
        all_val_feats = []
        for seed in range(42, 42 + n_rockets):
            r = MiniRocket(random_state=seed)
            all_train_feats.append(r.fit_transform(X_3d[tr]))
            all_val_feats.append(r.transform(X_3d[va]))

        X_tr = np.concatenate(all_train_feats, axis=1)
        X_va = np.concatenate(all_val_feats, axis=1)

        c = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
        c.fit(X_tr, y[tr])

        d = c.decision_function(X_va)
        es = np.exp(d - np.max(d, axis=1, keepdims=True))
        mm_probs[va] = es / es.sum(axis=1, keepdims=True)
        mm_preds[va] = np.argmax(mm_probs[va], axis=1)
        acc = accuracy_score(y[va], mm_preds[va])
        mm_scores.append(acc)
        print(f"  Fold {fold+1}: {acc:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    mm_cv = np.mean(mm_scores)
    print(f"  >> Multi-MiniROCKET CV: {mm_cv:.4f} +/- {np.std(mm_scores):.4f}", flush=True)

    # ========== MODEL 2: SVM on tsfresh (from Round 2) ==========
    print("\n--- Model 2: SVM + tsfresh Features + PCA ---", flush=True)
    from tsfresh import extract_features, select_features
    from tsfresh.utilities.dataframe_functions import impute

    ids = np.repeat(np.arange(100), 1460)
    time_vec = np.tile(np.arange(1460), 100)
    vals = X.flatten()
    df_ts = pd.DataFrame({'id': ids, 'time': time_vec, 'value': vals})

    extracted = extract_features(df_ts, column_id='id', column_sort='time',
                                 column_value='value', n_jobs=1)
    impute(extracted)

    y_series = pd.Series(y, index=extracted.index)
    X_ts = select_features(extracted, y_series, fdr_level=0.05)
    if X_ts.shape[1] == 0:
        X_ts = select_features(extracted, y_series, fdr_level=0.20)
    if X_ts.shape[1] == 0:
        X_ts = extracted.copy()

    ts_names = X_ts.columns.tolist()
    X_ts_vals = X_ts.values
    print(f"tsfresh selected {X_ts_vals.shape[1]} features", flush=True)

    svm_preds = np.zeros(100, dtype=int)
    svm_probs = np.zeros((100, 10))
    svm_scores = []

    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        t0 = time.time()
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=min(50, X_ts_vals.shape[1]), random_state=42)),
            ('svm', SVC(kernel='rbf', C=10, gamma='scale',
                       probability=True, random_state=42))
        ])
        pipe.fit(X_ts_vals[tr], y[tr])
        svm_probs[va] = pipe.predict_proba(X_ts_vals[va])
        svm_preds[va] = np.argmax(svm_probs[va], axis=1)
        acc = accuracy_score(y[va], svm_preds[va])
        svm_scores.append(acc)
        print(f"  Fold {fold+1}: {acc:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    svm_cv = np.mean(svm_scores)
    print(f"  >> SVM + tsfresh CV: {svm_cv:.4f} +/- {np.std(svm_scores):.4f}", flush=True)

    # ========== MODEL 3: XGBoost on tsfresh (regularized) ==========
    print("\n--- Model 3: XGBoost on tsfresh (strong regularization) ---", flush=True)
    import xgboost as xgb

    xgb_preds = np.zeros(100, dtype=int)
    xgb_probs = np.zeros((100, 10))
    xgb_scores = []

    xgb_params = {
        'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.05,
        'subsample': 0.6, 'colsample_bytree': 0.5,
        'reg_alpha': 1.0, 'reg_lambda': 2.0,
        'eval_metric': 'mlogloss', 'random_state': 42, 'n_jobs': -1,
    }

    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        t0 = time.time()
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_ts_vals[tr])
        X_va_s = sc.transform(X_ts_vals[va])

        m = xgb.XGBClassifier(**xgb_params)
        m.fit(X_tr_s, y[tr], eval_set=[(X_tr_s, y[tr])], verbose=False)
        xgb_probs[va] = m.predict_proba(X_va_s)
        xgb_preds[va] = np.argmax(xgb_probs[va], axis=1)
        acc = accuracy_score(y[va], xgb_preds[va])
        xgb_scores.append(acc)
        print(f"  Fold {fold+1}: {acc:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    xgb_cv = np.mean(xgb_scores)
    print(f"  >> XGBoost tsfresh CV: {xgb_cv:.4f} +/- {np.std(xgb_scores):.4f}", flush=True)

    # ========== MODEL 4: RF on tsfresh + statistical features ==========
    print("\n--- Model 4: Random Forest on tsfresh + engineered features ---", flush=True)
    from sklearn.ensemble import RandomForestClassifier

    def extract_stats_features(Xt):
        feats = []
        for ts in Xt:
            p, _ = find_peaks(ts)
            ac1 = np.corrcoef(ts[:-1], ts[1:])[0, 1] if len(ts) > 1 else 0
            feats.append([ts.mean(), ts.std(), skew(ts), kurtosis(ts),
                ts.min(), ts.max(), np.median(ts),
                np.sum(ts**2), np.sqrt(np.mean(ts**2)),
                len(p), np.sum(np.diff(np.sign(ts)) != 0) / (len(ts)-1),
                np.mean(ts > ts.mean()), np.abs(ts).mean(),
                0 if np.isnan(ac1) else ac1])
        return np.array(feats, dtype=float)

    X_stats = extract_stats_features(X)
    X_rf = np.nan_to_num(np.hstack([X_ts_vals, X_stats]), nan=0.0, posinf=0.0, neginf=0.0)

    rf_preds = np.zeros(100, dtype=int)
    rf_probs = np.zeros((100, 10))
    rf_scores = []

    for fold, (tr, va) in enumerate(skf.split(X_rf, y)):
        t0 = time.time()
        m = RandomForestClassifier(n_estimators=500, max_depth=6,
                                   min_samples_leaf=2, random_state=42, n_jobs=-1)
        m.fit(X_rf[tr], y[tr])
        rf_probs[va] = m.predict_proba(X_rf[va])
        rf_preds[va] = np.argmax(rf_probs[va], axis=1)
        acc = accuracy_score(y[va], rf_preds[va])
        rf_scores.append(acc)
        print(f"  Fold {fold+1}: {acc:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    rf_cv = np.mean(rf_scores)
    print(f"  >> Random Forest CV: {rf_cv:.4f} +/- {np.std(rf_scores):.4f}", flush=True)

    # ========== STACKING META-LEARNER ==========
    print("\n--- Stacking: Logistic Regression Meta-Learner ---", flush=True)
    # Collect qualifying models (CV >= 0.70)
    models = [
        ('MM', mm_cv, mm_probs, mm_preds),
        ('SVM', svm_cv, svm_probs, svm_preds),
        ('XGB', xgb_cv, xgb_probs, xgb_preds),
        ('RF', rf_cv, rf_probs, rf_preds),
    ]
    qualifying = [(n, p, preds) for n, cv, p, preds in models if cv >= 0.70]
    print(f"Qualifying: {[n for n,_,_ in qualifying]}", flush=True)

    if len(qualifying) >= 2:
        stack_X = np.hstack([p for _, p, _ in qualifying])
        stack_preds = np.zeros(100, dtype=int)
        for tr, va in skf.split(stack_X, y):
            lr = LogisticRegression(C=1.0, max_iter=1000, multi_class='multinomial',
                                    solver='lbfgs', random_state=42)
            lr.fit(stack_X[tr], y[tr])
            stack_preds[va] = lr.predict(stack_X[va])
        stack_acc = accuracy_score(y, stack_preds)
        print(f"  Stacking LOO: {stack_acc:.4f}", flush=True)
    else:
        stack_acc = 0
        stack_preds = None
        print("  <2 models qualify, skipping stacking", flush=True)

    # Weighted soft-vote of all qualifying models
    w_sum = sum(cv for _, cv, _, _ in models)
    ws_probs = sum(cv * p for _, cv, p, _ in models) / w_sum
    ws_preds = np.argmax(ws_probs, axis=1)
    ws_acc = accuracy_score(y, ws_preds)
    print(f"  Weighted soft-vote (all 4): {ws_acc:.4f}", flush=True)

    # Select best
    candidates = []
    if stack_preds is not None:
        candidates.append((stack_acc, 'Stacking Meta-Learner', stack_preds))
    candidates.append((ws_acc, 'Weighted Voting (4 models)', ws_preds))
    for n, cv, p, preds in models:
        candidates.append((cv, f'{n}', preds))

    best_acc, best_name, best_preds = max(candidates, key=lambda x: x[0])

    # ========== RESULTS ==========
    print("\n" + "=" * 60, flush=True)
    print("RESULTS", flush=True)
    print("=" * 60, flush=True)

    results = pd.DataFrame([
        (name, f"{acc:.4f}") for acc, name, _ in sorted(candidates, key=lambda x: -x[0])
    ], columns=['Model', 'Accuracy'])
    print(results.to_string(index=False), flush=True)

    cm = confusion_matrix(y, best_preds)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{best_name} — Confusion Matrix (CV, acc={best_acc:.4f})', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('confusion_matrix_final.png', dpi=150)
    plt.close()
    print(f"\nSaved confusion_matrix_final.png (best: {best_name}, acc={best_acc:.4f})", flush=True)

    print(f"\nClassification Report ({best_name}):", flush=True)
    print(classification_report(y, best_preds, target_names=class_names, digits=4), flush=True)

    print("\nPer-class accuracy:", flush=True)
    for cls in range(10):
        mask = y == cls
        ca = accuracy_score(y[mask], best_preds[mask])
        print(f"  {class_names[cls]:15s}: {ca:.2f} ({int(ca*10)}/10)", flush=True)

    # ========== FINAL RETRAINING ==========
    print("\n--- Final Retraining ---", flush=True)
    final_rockets = []
    for seed in range(42, 42 + n_rockets):
        r = MiniRocket(random_state=seed)
        Xfr = r.fit_transform(X_3d)
        final_rockets.append((r, Xfr))
    X_full_mm = np.concatenate([xfr for _, xfr in final_rockets], axis=1)
    final_ridge = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    final_ridge.fit(X_full_mm, y)
    print("Final Multi-MiniROCKET trained.", flush=True)

    final_ts_scaler = StandardScaler()
    X_ts_s = final_ts_scaler.fit_transform(X_ts_vals)
    final_pca = PCA(n_components=min(50, X_ts_vals.shape[1]), random_state=42)
    X_ts_pca = final_pca.fit_transform(X_ts_s)
    final_svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
    final_svm.fit(X_ts_pca, y)
    print("Final SVM trained.", flush=True)

    final_xgb_scaler = StandardScaler()
    X_xgb_s = final_xgb_scaler.fit_transform(X_ts_vals)
    final_xgb = xgb.XGBClassifier(**xgb_params)
    final_xgb.fit(X_xgb_s, y, verbose=False)
    print("Final XGBoost trained.", flush=True)

    final_rf = RandomForestClassifier(n_estimators=500, max_depth=6,
                                       min_samples_leaf=2, random_state=42, n_jobs=-1)
    final_rf.fit(X_rf, y)
    print("Final RF trained.", flush=True)

    if stack_preds is not None:
        stack_X_full = np.hstack([p for _, p, _ in qualifying])
        final_meta = LogisticRegression(C=1.0, max_iter=1000, multi_class='multinomial',
                                         solver='lbfgs', random_state=42)
        final_meta.fit(stack_X_full, y)
        print("Final meta-learner trained.", flush=True)

    # ========== TEST PREDICTION ==========
    if os.path.exists('test.csv'):
        print("\n--- Test Set Prediction ---", flush=True)
        df_test = pd.read_csv('test.csv', header=None)
        X_test_raw = df_test.values.astype(float)
        X_test = (X_test_raw - X_raw.min()) / (X_raw.max() - X_raw.min() + 1e-8)
        X_test3d = X_test.reshape(-1, 1, 1460)

        # Multi-MiniROCKET
        test_feats = [r.transform(X_test3d) for r, _ in final_rockets]
        X_test_mm = np.concatenate(test_feats, axis=1)
        td = final_ridge.decision_function(X_test_mm)
        tes = np.exp(td - np.max(td, axis=1, keepdims=True))
        test_mm_probs = tes / tes.sum(axis=1, keepdims=True)

        # tsfresh for test
        ids_test = np.repeat(np.arange(X_test.shape[0]), 1460)
        time_test = np.tile(np.arange(1460), X_test.shape[0])
        vals_test = X_test.flatten()
        df_ts_test = pd.DataFrame({'id': ids_test, 'time': time_test, 'value': vals_test})
        ext_test = extract_features(df_ts_test, column_id='id', column_sort='time',
                                     column_value='value', n_jobs=1)
        impute(ext_test)
        for col in ts_names:
            if col not in ext_test.columns:
                ext_test[col] = 0
        ext_test = ext_test[ts_names]

        # SVM on tsfresh
        X_test_ts = final_ts_scaler.transform(ext_test.values)
        X_test_ts_pca = final_pca.transform(X_test_ts)
        test_svm_probs = final_svm.predict_proba(X_test_ts_pca)

        # XGBoost on tsfresh
        X_test_xgb = final_xgb_scaler.transform(ext_test.values)
        test_xgb_probs = final_xgb.predict_proba(X_test_xgb)

        # RF on tsfresh + stats
        X_test_stats = extract_stats_features(X_test)
        X_test_rf = np.nan_to_num(np.hstack([ext_test.values, X_test_stats]), nan=0.0, posinf=0.0, neginf=0.0)
        test_rf_probs = final_rf.predict_proba(X_test_rf)

        # Weighted voting (same weights as CV)
        test_ws_probs = (mm_cv * test_mm_probs + svm_cv * test_svm_probs + xgb_cv * test_xgb_probs + rf_cv * test_rf_probs) / w_sum
        predictions = np.argmax(test_ws_probs, axis=1)

        print("Predictions:", predictions.tolist(), flush=True)
        print("Unique classes:", np.unique(predictions), flush=True)
        np.savetxt('predictions_final.csv', predictions, fmt='%d', delimiter=',')
        print("Saved predictions_final.csv", flush=True)
    else:
        print("\nNo test.csv found.", flush=True)

    print(f"\nTotal: {time.time()-t_all:.1f}s", flush=True)
    print("=== DONE ===", flush=True)
