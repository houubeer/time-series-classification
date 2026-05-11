You are an expert machine learning engineer. Your task is to build a complete time series classification pipeline from scratch. Follow every instruction below exactly. Do not make any assumption not explicitly stated here. If something is ambiguous, apply the most conservative and robust option described.

1. Context and Goal
   You have two files:

train.csv — 100 rows, 1461 columns, no header row
A test CSV (unlabeled) that will be provided later with the same structure but without column 0

Column 0 of train.csv is the target label (integer class 0–9, representing 10 appliance types: mobile phones, coffee machines, computer stations, fridges/freezers, Hi-Fi systems, lamps, laptops, microwave ovens, printers, televisions).
Columns 1 through 1460 are the raw time series — 1460 consecutive power consumption measurements for each appliance recording. They are NOT independent features. Each row is one complete time series sample.
Your goal: Build a model that predicts the appliance class (0–9) from its 1460-point power consumption time series. The final deliverable is a single 1D array of predicted class labels for the test set.
Target accuracy: ≥ 90% on cross-validation. The dataset is perfectly balanced (10 samples per class), so accuracy is the correct metric.

2. Environment Setup
   Install and import the following. Do not use any other libraries unless they are standard Python (numpy, pandas, matplotlib, seaborn, scipy):
   pip install scikit-learn xgboost sktime tsfresh catch22 dtaidistance shap
   pythonimport numpy as np
   import pandas as pd
   import matplotlib.pyplot as plt
   import seaborn as sns
   from sklearn.preprocessing import StandardScaler, LabelEncoder
   from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
   from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
   from sklearn.linear_model import RidgeClassifierCV
   from sklearn.ensemble import RandomForestClassifier, VotingClassifier
   from sklearn.pipeline import Pipeline
   import xgboost as xgb
   import warnings
   warnings.filterwarnings('ignore')
   np.random.seed(42)

3. Data Loading
   Load the data exactly as follows. The file has no header:
   pythondf = pd.read_csv('train.csv', header=None)
   y = df[0].values.astype(int) # Target: integers 0–9
   X_raw = df.drop(columns=[0]).values # Shape: (100, 1460), dtype float64
   Verify:

X_raw.shape must be (100, 1460)
np.unique(y) must be [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
Each class must have exactly 10 samples: pd.Series(y).value_counts() must show 10 for all 10 classes
Print these verifications. If any check fails, stop and report the exact error.

4. Exploratory Data Analysis (EDA)
   Perform the following EDA. Include all plots and print all statistics:
   4.1 — Missing value check
   pythonprint("Missing values:", np.isnan(X_raw).sum())
   print("Infinite values:", np.isinf(X_raw).sum())
   If any NaN or Inf values are found, replace them with the column mean using np.nanmean. Do not drop any row or column.
   4.2 — Per-class time series visualization
   Plot one representative sample (index 0 within each class) for all 10 classes in a 2×5 subplot grid. Title each subplot with its class index. This reveals the shape of each appliance's power signature.
   4.3 — Per-class mean and variance
   For each of the 10 classes, compute and print: mean of all values, standard deviation of all values, min, max. This confirms that classes have distinguishable statistical signatures.
   4.4 — Global variance per time step
   Compute np.var(X_raw, axis=0) and plot it as a line chart. This shows which time steps carry the most discriminative information.

5. Preprocessing
   5.1 — Normalization
   Normalize each time series independently (per-row z-score). This ensures that amplitude differences between recordings do not dominate over shape differences:
   pythonX_means = X_raw.mean(axis=1, keepdims=True)
   X_stds = X_raw.std(axis=1, keepdims=True)
   X_stds[X_stds == 0] = 1 # Avoid division by zero
   X_norm = (X_raw - X_means) / X_stds
   Do NOT apply StandardScaler column-wise here. Column-wise scaling would treat time steps as independent features and destroy temporal structure.
   5.2 — 3D reshape for sktime-compatible models
   pythonX_3d = X_norm.reshape(100, 1, 1460) # (n_samples, n_channels, n_timesteps)

6. Feature Extraction with tsfresh
   tsfresh extracts 700+ statistical, spectral, and temporal features from each time series. Apply Benjamini-Hochberg-corrected hypothesis testing to retain only features that are statistically relevant to the target, controlling the false discovery rate.
   pythonfrom tsfresh import extract_features, select_features
   from tsfresh.utilities.dataframe_functions import impute

# Reshape X_norm to long format for tsfresh: columns = [id, time, value]

ids = np.repeat(np.arange(100), 1460)
time = np.tile(np.arange(1460), 100)
vals = X_norm.flatten()

df_ts = pd.DataFrame({'id': ids, 'time': time, 'value': vals})

# Extract all features

extracted = extract_features(df_ts, column_id='id', column_sort='time',
column_value='value', n_jobs=1)

# Impute NaN/Inf in extracted features (tsfresh may produce them)

impute(extracted)

# Select only statistically relevant features (BH correction, FDR ≤ 0.05)

y_series = pd.Series(y, index=extracted.index)
X_tsfresh = select_features(extracted, y_series, fdr_level=0.05)

print(f"tsfresh kept {X_tsfresh.shape[1]} features out of {extracted.shape[1]}")
Print the number of features kept. If zero features are kept, increase fdr_level to 0.2 and retry once. If still zero, use all extracted features without selection.
Normalize the tsfresh features column-wise (this IS correct here because these are now independent statistical summaries, not time steps):
pythonscaler = StandardScaler()
X_tsfresh_scaled = scaler.fit_transform(X_tsfresh)
Store scaler and X_tsfresh column names — you will need them to transform the test set.

7. Model Training
   Train and evaluate three distinct models. Use StratifiedKFold(n_splits=10, shuffle=True, random_state=42) as your cross-validation strategy for all models. With 100 samples and 10 classes, 10-fold CV gives 90 training / 10 validation samples per fold, and every fold has exactly 1 sample per class in validation — which is correct and complete.
   Do NOT use a random train/test split at any point. All performance estimates must come exclusively from cross-validation.
   7.1 — Model A: MiniROCKET + RidgeClassifierCV (Primary model)
   MiniROCKET is the current state-of-the-art for time series classification on small datasets. It transforms each time series into ~10,000 random convolutional features, then applies a simple linear classifier. It almost never overfits and runs in seconds.
   pythonfrom sktime.transformations.panel.rocket import MiniRocket

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
rocket_scores = []
rocket_all_preds = np.zeros(100, dtype=int)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_3d, y)): # Fit ROCKET on training fold only
rocket = MiniRocket(random_state=42)
X_train_r = rocket.fit_transform(X_3d[train_idx])
X_val_r = rocket.transform(X_3d[val_idx])

    # Ridge classifier with built-in alpha selection
    clf = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    clf.fit(X_train_r, y[train_idx])

    preds = clf.predict(X_val_r)
    rocket_all_preds[val_idx] = preds
    rocket_scores.append(accuracy_score(y[val_idx], preds))
    print(f"  Fold {fold+1}: {rocket_scores[-1]:.4f}")

print(f"\nMiniROCKET CV Accuracy: {np.mean(rocket_scores):.4f} ± {np.std(rocket_scores):.4f}")
7.2 — Model B: XGBoost on tsfresh features
XGBoost on the statistically-selected tsfresh features provides a strong tree-based baseline. Use early stopping inside each fold to prevent overfitting:
pythonxgb_scores = []
xgb_all_preds = np.zeros(100, dtype=int)

xgb_params = {
'n_estimators': 300,
'max_depth': 3, # Shallow trees to avoid overfit on 100 samples
'learning_rate': 0.05,
'subsample': 0.8,
'colsample_bytree': 0.7,
'use_label_encoder': False,
'eval_metric': 'mlogloss',
'random_state': 42,
'n_jobs': -1
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X_tsfresh_scaled, y)):
model = xgb.XGBClassifier(\*\*xgb_params)
model.fit(
X_tsfresh_scaled[train_idx], y[train_idx],
eval_set=[(X_tsfresh_scaled[val_idx], y[val_idx])],
verbose=False
)
preds = model.predict(X_tsfresh_scaled[val_idx])
xgb_all_preds[val_idx] = preds
xgb_scores.append(accuracy_score(y[val_idx], preds))
print(f" Fold {fold+1}: {xgb_scores[-1]:.4f}")

print(f"\nXGBoost CV Accuracy: {np.mean(xgb_scores):.4f} ± {np.std(xgb_scores):.4f}")
7.3 — Model C: 1-Nearest Neighbour with DTW distance
DTW (Dynamic Time Warping) is a gold-standard similarity measure for time series that handles slight temporal shifts. 1-NN with DTW has no hyperparameters that can overfit and is a strong baseline for small datasets:
pythonfrom dtaidistance import dtw

dtw_scores = []
dtw_all_preds = np.zeros(100, dtype=int)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_norm, y)):
X_train_dtw = X_norm[train_idx]
X_val_dtw = X_norm[val_idx]
y_train_dtw = y[train_idx]

    fold_preds = []
    for ts in X_val_dtw:
        # Compute DTW distance from this sample to all training samples
        # window=50 (Sakoe-Chiba band) limits warp path for speed + regularization
        dists = [dtw.distance(ts, X_train_dtw[i], window=50)
                 for i in range(len(X_train_dtw))]
        nearest = np.argmin(dists)
        fold_preds.append(y_train_dtw[nearest])

    fold_preds = np.array(fold_preds)
    dtw_all_preds[val_idx] = fold_preds
    dtw_scores.append(accuracy_score(y[val_idx], fold_preds))
    print(f"  Fold {fold+1}: {dtw_scores[-1]:.4f}")

print(f"\n1-NN DTW CV Accuracy: {np.mean(dtw_scores):.4f} ± {np.std(dtw_scores):.4f}")

8. Model Comparison and Selection
   8.1 — Print a summary table
   pythonresults = {
   'MiniROCKET': (np.mean(rocket_scores), np.std(rocket_scores)),
   'XGBoost': (np.mean(xgb_scores), np.std(xgb_scores)),
   '1-NN DTW': (np.mean(dtw_scores), np.std(dtw_scores)),
   }
   print("\n--- Model Comparison ---")
   for name, (mean, std) in sorted(results.items(), key=lambda x: -x[1][0]):
   print(f"{name:20s}: {mean:.4f} ± {std:.4f}")
   8.2 — Confusion matrices
   Plot a confusion matrix for each model using the out-of-fold predictions (rocket_all_preds, xgb_all_preds, dtw_all_preds). Use seaborn.heatmap with annot=True, fmt='d'. Label axes with appliance class indices 0–9. This reveals which appliances are confused with each other.
   8.3 — Select the final model
   Apply the following decision rule exactly:

If MiniROCKET mean CV accuracy ≥ 0.90 → use MiniROCKET as the final model.
Else if XGBoost mean CV accuracy ≥ 0.90 → use XGBoost as the final model.
Else if 1-NN DTW mean CV accuracy ≥ 0.90 → use 1-NN DTW as the final model.
Else → build a soft-voting ensemble of all three models that individually achieved ≥ 0.80, by averaging their class probability estimates and taking the argmax. If no model reached 0.80, use the one with the highest mean CV accuracy regardless.

Print which model was selected and why.
8.4 — Ensemble (only if triggered by rule above)
For the soft-voting ensemble, convert Ridge predictions to probabilities using decision_function + softmax. Average probabilities from all qualifying models. Take np.argmax of averaged probabilities as the final prediction.

9. Overfitting Diagnostics
   Perform the following checks. Print results and flag any issues:
   9.1 — Variance check: If np.std(rocket*scores) (or equivalent for selected model) is > 0.15, flag it as high variance and recommend increasing regularization.
   9.2 — Learning curve: Plot training accuracy vs. validation accuracy across folds for the selected model. If training accuracy is consistently 1.0 and validation accuracy is < 0.85, flag as overfitting.
   9.3 — Feature importance (XGBoost only): If XGBoost was selected, plot the top 20 most important tsfresh features using model.feature_importances*. Print the feature names. If any single feature has importance > 0.5 (more than half the total), flag as potential overfitting to a spurious feature.
   9.4 — SHAP analysis (XGBoost only): If XGBoost was selected, compute SHAP values on the full training set using shap.TreeExplainer. Plot a summary beeswarm plot showing the top 15 features. This gives human-interpretable insight into which tsfresh statistics drive the predictions.

10. Final Model Training
    Retrain the selected model on all 100 training samples (no hold-out). This uses every available labeled example to maximize predictive power on the test set.
    For MiniROCKET:
    pythonfinal_rocket = MiniRocket(random_state=42)
    X_all_rocket = final_rocket.fit_transform(X_3d)
    final_clf = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    final_clf.fit(X_all_rocket, y)
    print("Final MiniROCKET trained on all 100 samples.")
    For XGBoost:
    pythonfinal_xgb = xgb.XGBClassifier(\*\*xgb_params)
    final_xgb.fit(X_tsfresh_scaled, y, verbose=False)
    print("Final XGBoost trained on all 100 samples.")
    For 1-NN DTW: No explicit training step — 1-NN stores the training set. Keep X_norm and y as the training reference.

11. Test Set Prediction
    When the test CSV is provided (same format as train.csv but without column 0):
    pythondf_test = pd.read_csv('test.csv', header=None)
    X_test_raw = df_test.values.astype(float)

# Step 1: Per-row z-score normalization (exactly as training)

test_means = X_test_raw.mean(axis=1, keepdims=True)
test_stds = X_test_raw.std(axis=1, keepdims=True)
test_stds[test_stds == 0] = 1
X_test_norm = (X_test_raw - test_means) / test_stds

# Step 2 (if MiniROCKET): reshape and transform

X_test_3d = X_test_norm.reshape(-1, 1, 1460)
X_test_rocket = final_rocket.transform(X_test_3d)
predictions = final_clf.predict(X_test_rocket)

# OR Step 2 (if XGBoost): extract tsfresh features and apply same scaler

# (same long-format conversion as training, then scaler.transform — NOT fit_transform)

# OR Step 2 (if 1-NN DTW): compute DTW distances to full training set

# Step 3: Output

print("Predictions:", predictions)
print("Shape:", predictions.shape)
np.savetxt('predictions.csv', predictions, fmt='%d', delimiter=',')
The test CSV does not have a target column — do not attempt to read or drop column 0 from it.

12. Output and Reporting
    At the end of the notebook, produce the following in order:

Model comparison table (Section 8.1) — printed as a formatted pandas DataFrame
Confusion matrix for the selected model — seaborn heatmap, labeled with class indices 0–9
Per-class classification report — classification_report(y, selected_model_oof_preds, digits=4)
Final prediction vector printed in full: print(predictions.tolist())
predictions.csv saved to disk — one integer per line, no header, no index

13. Hard Constraints — Do Not Violate

Never use a random train/test split as a performance estimate. All evaluation is via StratifiedKFold(n_splits=10).
Never call fit_transform on the test set for the tsfresh scaler. Use transform only.
Never fit MiniROCKET on the test set. Fit on training fold only; call transform on validation and test.
Never tune hyperparameters by looking at out-of-fold predictions and then retraining with different params outside a CV loop. Any hyperparameter search must happen inside the CV loop.
Never drop any of the 100 training samples for any reason. All 100 must be used.
Never apply column-wise normalization to the raw 1460 time-step columns — that would treat time steps as features.
Never shuffle the test set predictions — they must correspond row-for-row to the test CSV input order.
Never use a deep learning model (LSTM, CNN, Transformer) without adding dropout ≥ 0.4 and L2 regularization, because 100 samples is far too small for deep learning without heavy regularization. Prefer MiniROCKET instead.
The appliance class labels are integers 0–9. The output vector must contain only integers 0–9, one per test sample, in input order.
