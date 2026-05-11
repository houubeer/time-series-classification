import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, BaggingClassifier
from sktime.transformations.panel.rocket import MiniRocket
from scipy.optimize import minimize
import warnings, os, sys, time

warnings.filterwarnings('ignore')
np.random.seed(42)

if __name__ == '__main__':
    if sys.platform == 'win32':
        import multiprocessing as mp
        mp.freeze_support()

    print("=" * 60, flush=True)
    print("FINAL OPTIMIZATION - Best Ensemble", flush=True)
    print("=" * 60, flush=True)
    t_all = time.time()

    df = pd.read_csv('train.csv', header=None)
    y = df[0].values.astype(int)
    X_raw = df.drop(columns=[0]).values.astype(float)

    X = (X_raw - X_raw.min()) / (X_raw.max() - X_raw.min() + 1e-8)
    X_3d = X.reshape(100, 1, 1460)

    print(f"Data: {X.shape}, classes: {np.unique(y)}", flush=True)
    class_names = ['Mobile', 'Coffee', 'Computer', 'Fridge', 'Hi-Fi',
                   'Lamp', 'Laptop', 'Microwave', 'Printer', 'TV']

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    from tsfresh import extract_features, select_features
    from tsfresh.utilities.dataframe_functions import impute

    print("\n--- Extracting tsfresh features ---", flush=True)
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
    print(f"tsfresh: {X_ts_vals.shape[1]} features", flush=True)

    print("\n--- Building models ---", flush=True)
    all_probs = {}
    cv_scores = {}

    import xgboost as xgb

    print("\n[M1] MiniROCKET (10 seeds)", flush=True)
    mm_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_3d, y)):
        all_train_feats = []
        all_val_feats = []
        for seed in range(42, 52):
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
    print(f"  CV: {accuracy_score(y, np.argmax(mm_probs, axis=1)):.4f}", flush=True)
    all_probs['MM'] = mm_probs.copy()
    cv_scores['MM'] = accuracy_score(y, np.argmax(mm_probs, axis=1))

    print("\n[M2] tsfresh + Ridge", flush=True)
    ridge_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_ts_vals[tr])
        X_va = sc.transform(X_ts_vals[va])
        m = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
        m.fit(X_tr, y[tr])
        d = m.decision_function(X_va)
        es = np.exp(d - np.max(d, axis=1, keepdims=True))
        ridge_probs[va] = es / es.sum(axis=1, keepdims=True)
    print(f"  CV: {accuracy_score(y, np.argmax(ridge_probs, axis=1)):.4f}", flush=True)
    all_probs['Ridge'] = ridge_probs.copy()
    cv_scores['Ridge'] = accuracy_score(y, np.argmax(ridge_probs, axis=1))

    print("\n[M3] tsfresh + SVM (C=5)", flush=True)
    svm_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_ts_vals[tr])
        X_va = sc.transform(X_ts_vals[va])
        pca = PCA(n_components=min(50, X_ts_vals.shape[1]), random_state=42)
        X_tr = pca.fit_transform(X_tr)
        X_va = pca.transform(X_va)
        m = SVC(kernel='rbf', C=5, gamma='scale', probability=True, random_state=42)
        m.fit(X_tr, y[tr])
        svm_probs[va] = m.predict_proba(X_va)
    print(f"  CV: {accuracy_score(y, np.argmax(svm_probs, axis=1)):.4f}", flush=True)
    all_probs['SVM'] = svm_probs.copy()
    cv_scores['SVM'] = accuracy_score(y, np.argmax(svm_probs, axis=1))

    print("\n[M4] tsfresh + XGBoost", flush=True)
    xgb_probs = np.zeros((100, 10))
    xgb_params = {'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.05,
                  'subsample': 0.6, 'colsample_bytree': 0.5, 'reg_alpha': 1.0, 
                  'reg_lambda': 2.0, 'eval_metric': 'mlogloss', 'random_state': 42, 'n_jobs': -1}
    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_ts_vals[tr])
        X_va = sc.transform(X_ts_vals[va])
        m = xgb.XGBClassifier(**xgb_params)
        m.fit(X_tr, y[tr], eval_set=[(X_tr, y[tr])], verbose=False)
        xgb_probs[va] = m.predict_proba(X_va)
    print(f"  CV: {accuracy_score(y, np.argmax(xgb_probs, axis=1)):.4f}", flush=True)
    all_probs['XGB'] = xgb_probs.copy()
    cv_scores['XGB'] = accuracy_score(y, np.argmax(xgb_probs, axis=1))

    print("\n[M5] tsfresh + ExtraTrees (depth=10)", flush=True)
    et_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_ts_vals[tr])
        X_va = sc.transform(X_ts_vals[va])
        m = ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, 
                                 random_state=42, n_jobs=-1)
        m.fit(X_tr, y[tr])
        et_probs[va] = m.predict_proba(X_va)
    print(f"  CV: {accuracy_score(y, np.argmax(et_probs, axis=1)):.4f}", flush=True)
    all_probs['ET'] = et_probs.copy()
    cv_scores['ET'] = accuracy_score(y, np.argmax(et_probs, axis=1))

    print("\n[M6] MiniROCKET + Bagging", flush=True)
    mm_bag_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_3d, y)):
        all_train_feats = []
        all_val_feats = []
        for seed in range(42, 52):
            r = MiniRocket(random_state=seed)
            all_train_feats.append(r.fit_transform(X_3d[tr]))
            all_val_feats.append(r.transform(X_3d[va]))
        X_tr = np.concatenate(all_train_feats, axis=1)
        X_va = np.concatenate(all_val_feats, axis=1)
        from sklearn.linear_model import RidgeClassifier
        base = RidgeClassifier(alpha=1.0)
        m = BaggingClassifier(estimator=base, n_estimators=10, random_state=42, n_jobs=-1)
        m.fit(X_tr, y[tr])
        d = m.decision_function(X_va)
        es = np.exp(d - np.max(d, axis=1, keepdims=True))
        mm_bag_probs[va] = es / es.sum(axis=1, keepdims=True)
    print(f"  CV: {accuracy_score(y, np.argmax(mm_bag_probs, axis=1)):.4f}", flush=True)
    all_probs['MM_Bag'] = mm_bag_probs.copy()
    cv_scores['MM_Bag'] = accuracy_score(y, np.argmax(mm_bag_probs, axis=1))

    print("\n[M7] tsfresh + RF", flush=True)
    rf_probs = np.zeros((100, 10))
    for fold, (tr, va) in enumerate(skf.split(X_ts_vals, y)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_ts_vals[tr])
        X_va = sc.transform(X_ts_vals[va])
        m = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, 
                                   random_state=42, n_jobs=-1)
        m.fit(X_tr, y[tr])
        rf_probs[va] = m.predict_proba(X_va)
    print(f"  CV: {accuracy_score(y, np.argmax(rf_probs, axis=1)):.4f}", flush=True)
    all_probs['RF'] = rf_probs.copy()
    cv_scores['RF'] = accuracy_score(y, np.argmax(rf_probs, axis=1))

    print(f"\nTotal models: {len(all_probs)}", flush=True)
    print("All CV:", {k: f"{v:.4f}" for k, v in cv_scores.items()}, flush=True)

    print("\n" + "=" * 50, flush=True)
    print("ENSEMBLE OPTIMIZATION", flush=True)
    print("=" * 50, flush=True)

    model_names = list(all_probs.keys())
    prob_matrix = np.stack([all_probs[m] for m in model_names], axis=0)

    def opt_func(weights):
        w = np.abs(weights)
        w = w / w.sum()
        combined = np.tensordot(w, prob_matrix, axes=([0], [0]))
        preds = np.argmax(combined, axis=1)
        return -accuracy_score(y, preds)

    print("\n--- Extensive Weight Optimization (500 restarts) ---", flush=True)
    best_acc = 0
    best_weights = None

    for i in range(500):
        x0 = np.random.rand(len(model_names))
        res = minimize(opt_func, x0, method='Nelder-Mead', options={'maxiter': 5000})
        acc = -res.fun
        if acc > best_acc:
            best_acc = acc
            best_weights = np.abs(res.x)
            best_weights = best_weights / best_weights.sum()

    print(f"  Best: {best_acc:.4f}", flush=True)
    print(f"  Weights: {dict(zip(model_names, np.round(best_weights, 3)))}", flush=True)

    print("\n--- Top-K Ensembles ---", flush=True)
    for k in [4, 5, 6, 7]:
        top_k = sorted(cv_scores.items(), key=lambda x: -x[1])[:k]
        top_k_names = [m for m, _ in top_k]
        top_k_sum = sum(cv_scores[m] for m in top_k_names)
        top_k_probs = sum(cv_scores[m] * all_probs[m] for m in top_k_names) / top_k_sum
        top_k_acc = accuracy_score(y, np.argmax(top_k_probs, axis=1))
        print(f"  Top-{k}: {top_k_acc:.4f}", flush=True)

    print("\n--- Stacking ---", flush=True)
    stack_X = np.hstack([all_probs[m] for m in model_names])
    stack_preds = np.zeros(100, dtype=int)
    for tr, va in skf.split(stack_X, y):
        lr = LogisticRegression(C=0.5, max_iter=1000, multi_class='multinomial', solver='lbfgs', random_state=42)
        lr.fit(stack_X[tr], y[tr])
        stack_preds[va] = lr.predict(stack_X[va])
    stack_acc = accuracy_score(y, stack_preds)
    print(f"  Stacking: {stack_acc:.4f}", flush=True)

    final_preds_opt = np.argmax(np.tensordot(best_weights, prob_matrix, axes=([0], [0])), axis=1)
    final_acc_opt = accuracy_score(y, final_preds_opt)

    top6 = sorted(cv_scores.items(), key=lambda x: -x[1])[:6]
    top6_names = [m for m, _ in top6]
    top6_sum = sum(cv_scores[m] for m in top6_names)
    top6_probs = sum(cv_scores[m] * all_probs[m] for m in top6_names) / top6_sum
    final_preds_top6 = np.argmax(top6_probs, axis=1)
    final_acc_top6 = accuracy_score(y, final_preds_top6)

    all_accs = [
        (final_acc_opt, 'Optimized', final_preds_opt),
        (final_acc_top6, 'Top-6', final_preds_top6),
        (stack_acc, 'Stacking', stack_preds),
    ]

    best_acc_final, best_name, final_preds = max(all_accs, key=lambda x: x[0])

    print("\n" + "=" * 60, flush=True)
    print(f"RESULTS - Best: {best_name} = {best_acc_final:.4f}", flush=True)
    print("=" * 60, flush=True)

    cm = confusion_matrix(y, final_preds)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{best_name} — {best_acc_final:.4f}', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('confusion_matrix_final_opt.png', dpi=150)
    plt.close()
    print(f"\nSaved confusion_matrix_final_opt.png", flush=True)

    print("\nPer-class accuracy:", flush=True)
    for cls in range(10):
        mask = y == cls
        ca = accuracy_score(y[mask], final_preds[mask])
        print(f"  {class_names[cls]:15s}: {ca:.2f} ({int(ca*10)}/10)", flush=True)

    print(f"\nTotal: {time.time()-t_all:.1f}s", flush=True)
    print("=== DONE ===", flush=True)