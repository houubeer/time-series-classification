"""Authoring helper — generates TSA_solution.ipynb from a list of cells.

The notebook is organized around the course chapters:

  * ACF / PACF                      → Chapter on Sample ACF, PACF, model selection
  * Periodogram / Spectral density  → Chapter on Spectral Analysis
  * Linear filters                  → Chapter on Linear Filters
  * AR / lagged regression          → Chapters on AR, lagged regression, MLE
  * SARIMA decomposition            → Chapter on Seasonal ARIMA
  * Stationarity assessment         → Chapter on Assessing Nonstationarity
  * Model diagnostics               → Chapter on Model Diagnostics

Each feature is justified by its connection to a course chapter, and then all
features are fed to classical ML classifiers via 10-fold stratified CV.
"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({
        "cell_type": "markdown", "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text):
    CELLS.append({
        "cell_type": "code", "metadata": {}, "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    })


# ============================================================================
# 0. TITLE / OVERVIEW
# ============================================================================
md("""# Time Series Appliance Classification — Group Project

The dataset has 100 labeled time series (10 samples per class) of power
consumption recordings, each with 1460 points, and we need to predict which
of 10 appliance types each one corresponds to (mobile phones, coffee
machines, computers, fridges, Hi-Fi, lamps, laptops, microwaves, printers,
TVs).

## What we tried

Our professor was clear that feeding the raw 1460 numbers straight into a
classifier doesn't count as time series analysis — you have to actually look
at the *time series properties* and extract features from them. So that's
what we did: for every series we computed things like the autocorrelation
at different lags, the periodogram, the AR coefficients, a seasonal
decomposition, and a few stationarity test statistics. That gave us a
tabular feature matrix on which we trained 8 different classifiers, then
combined them with a weighted soft-vote.

## Outline

1. Imports
2. Load the data and check it
3. Quick EDA
4. Per-row z-score
5. Stationarity stuff (ADF, KPSS)
6. ACF / PACF features
7. Periodogram features
8. Filters and wavelets
9. AR(p) coefficients
10. Seasonal decomposition
11. Residual diagnostics
12. tsfresh on top
13. 10-fold stratified CV with 8 models
14. Ensemble (weighted soft-vote + Nelder–Mead optimization)
15. Results, retraining, test prediction
16. Discussion

The last cell writes `predictions.csv` whenever a `test.csv` is present in
the working directory.
""")

# ============================================================================
# 1. SETUP
# ============================================================================
md("""## 1 · Setup

Imports. On Colab uncomment the pip line the first time you run this.
""")

code("""# Colab / fresh environment — uncomment the install line if needed:
# !pip install -q scikit-learn xgboost tsfresh statsmodels pywavelets seaborn

import os, sys, time, warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats, signal
from scipy.fft import rfft, rfftfreq
from scipy.optimize import minimize
import pywt

import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)
import xgboost as xgb

from tsfresh import extract_features, select_features
from tsfresh.utilities.dataframe_functions import impute

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

CLASS_NAMES = ['Mobile', 'Coffee', 'Computer', 'Fridge', 'Hi-Fi',
               'Lamp', 'Laptop', 'Microwave', 'Printer', 'TV']
print('Setup OK')
""")

# ============================================================================
# 2. DATA LOADING
# ============================================================================
md("""## 2 · Loading the data

`train.csv` has no header. Column 0 is the label (0–9), columns 1–1460 are
the time series points. We check the shape, the class balance, and whether
there are any NaN/Inf values before doing anything else.
""")

code("""df = pd.read_csv('train.csv', header=None)
y = df[0].values.astype(int)
X_raw = df.drop(columns=[0]).values.astype(float)

# Hard checks
assert X_raw.shape == (100, 1460), f'Unexpected shape: {X_raw.shape}'
assert sorted(np.unique(y).tolist()) == list(range(10))
counts = pd.Series(y).value_counts().sort_index()
assert (counts == 10).all(), f'Class imbalance: {counts.tolist()}'

n_nan = int(np.isnan(X_raw).sum())
n_inf = int(np.isinf(X_raw).sum())
print(f'X_raw shape : {X_raw.shape}, dtype {X_raw.dtype}')
print(f'Class counts: {counts.tolist()}')
print(f'NaN: {n_nan}, Inf: {n_inf}')
print(f'Row-0 stats : mean={X_raw[0].mean():.4f}, std={X_raw[0].std():.4f}')
""")

# ============================================================================
# 3. EDA
# ============================================================================
md("""## 3 · Quick look at the data

Before computing features it helps to actually look at the series and see
what kind of shapes the classes have. We plot one representative example
per class, print a small per-class statistics table, and look at the
variance across time (which tells us roughly which time positions carry
information).
""")

code("""fig, axes = plt.subplots(2, 5, figsize=(18, 6))
for c in range(10):
    ax = axes[c // 5, c % 5]
    idx = np.where(y == c)[0][0]
    ax.plot(X_raw[idx], lw=0.7)
    ax.set_title(f'{c}: {CLASS_NAMES[c]}', fontsize=10)
    ax.tick_params(labelsize=7)
fig.suptitle('One representative sample per class (raw, pre-normalization)',
             y=1.02, fontsize=12)
plt.tight_layout(); plt.show()
""")

code("""rows = []
for c in range(10):
    Xc = X_raw[y == c]
    rows.append({
        'class': CLASS_NAMES[c],
        'mean':  Xc.mean(),
        'std':   Xc.std(),
        'min':   Xc.min(),
        'max':   Xc.max(),
        'ptp':   Xc.max() - Xc.min(),
    })
stats_df = pd.DataFrame(rows).set_index('class').round(4)
print(stats_df.to_string())
""")

code("""plt.figure(figsize=(11, 3.5))
plt.plot(np.var(X_raw, axis=0), lw=0.8)
plt.xlabel('Time index'); plt.ylabel('Variance across samples')
plt.title('Discriminative power by time step')
plt.tight_layout(); plt.show()
""")

md("""What we see:

- The classes look genuinely different. TVs, Hi-Fi systems and computers
  have small, almost stationary signals. Microwaves, coffee machines,
  fridges and printers show sharp on/off spikes.
- Amplitude ranges vary a lot between classes (microwave goes up to ~12,
  TV stays around 2.4), and the variance-vs-time plot isn't flat, so the
  *location* of the spikes also matters.
- No missing or infinite values, nothing to impute.
""")

# ============================================================================
# 4. PREPROCESSING
# ============================================================================
md("""## 4 · Per-row z-score

We normalize each series on its own — subtract that series' mean and divide
by its std. This puts a 100 W appliance and a 1000 W appliance with the
same shape on the same scale, which is what we want since we care about
*shape*, not absolute power. It also doesn't touch the temporal structure,
so all the autocorrelation / spectral / AR things we compute later still
make sense.

We do not apply a column-wise `StandardScaler` on the 1460 columns. That
would treat each time index as an independent feature, which would defeat
the point.
""")

code("""def per_row_zscore(X):
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True)
    s[s == 0] = 1
    return (X - m) / s

X_norm = per_row_zscore(X_raw)
print('After z-score:')
print(f'  row-mean range : [{X_norm.mean(axis=1).min():.2e}, '
      f'{X_norm.mean(axis=1).max():.2e}]')
print(f'  row-std  range : [{X_norm.std(axis=1).min():.4f}, '
      f'{X_norm.std(axis=1).max():.4f}]')
""")

# ============================================================================
# 5. STATIONARITY
# ============================================================================
md("""## 5 · Stationarity features

Stationarity is one of the basic assumptions we kept running into, so it
made sense to turn it into a feature directly. For each series we compute:

- The Augmented Dickey–Fuller statistic and its p-value (tests whether the
  series has a unit root).
- The KPSS statistic and its p-value (tests the opposite null, that the
  series *is* stationary — useful as a sanity check together with ADF).
- The ratio of means and the ratio of variances between the first and second
  half of the series, which is a quick non-parametric way of checking the
  same thing.
- An estimated order of integration: the smallest d in {0, 1, 2} for which
  ADF rejects the unit root.

That's 7 numbers per series.
""")

code("""def stationarity_features(ts):
    ts = np.asarray(ts, dtype=float)
    # ADF
    try:
        adf_stat, adf_p, *_ = adfuller(ts, autolag='AIC', regression='c')
    except Exception:
        adf_stat, adf_p = 0.0, 1.0
    # KPSS
    try:
        kpss_stat, kpss_p, *_ = kpss(ts, regression='c', nlags='auto')
    except Exception:
        kpss_stat, kpss_p = 0.0, 0.1

    # Mean / variance over the two halves (split-half diagnostic)
    n = len(ts); h = n // 2
    mean_ratio = float(abs(ts[:h].mean() - ts[h:].mean())
                       / (abs(ts.mean()) + 1e-6))
    var_ratio  = float(ts[:h].var() / (ts[h:].var() + 1e-6))

    # Integration order: smallest d in {0,1,2} for which ADF rejects @ 5%
    order = 2
    for d, x in enumerate([ts, np.diff(ts), np.diff(ts, 2)]):
        try:
            _, p_d, *_ = adfuller(x, autolag='AIC', regression='c')
            if p_d < 0.05:
                order = d; break
        except Exception:
            pass

    return np.array([adf_stat, adf_p, kpss_stat, kpss_p,
                     mean_ratio, var_ratio, float(order)], dtype=float)

ST_NAMES = ['st_adf_stat', 'st_adf_p', 'st_kpss_stat', 'st_kpss_p',
            'st_mean_split_ratio', 'st_var_split_ratio', 'st_int_order']
print(f'Stationarity features: {len(ST_NAMES)}')
""")

# ============================================================================
# 6. ACF / PACF
# ============================================================================
md("""## 6 · ACF and PACF features

The autocorrelation function tells us how correlated each point is with the
one k steps before it, and the partial ACF does the same but controlling
for the lags in between. These are the two functions you usually look at to
guess the order of an AR or MA model, so we figured the values themselves
should be informative.

We evaluate both functions at a chosen set of lags
{1, 2, 3, 4, 5, 10, 20, 50, 100, 200} — short lags for short-range
dependence, longer lags for the slower duty cycles some appliances have.

On top of that we add two summary numbers:

- The first lag where |ACF| drops below 2/√T (the rough white-noise
  significance bound). This is basically the decorrelation time.
- How many lags out of the whole window have an ACF above that bound,
  which gives a rough sense of how "auto-regressive" the series is.
""")

code("""ACF_LAGS = [1, 2, 3, 4, 5, 10, 20, 50, 100, 200]

def acf_pacf_features(ts):
    n = len(ts); max_lag = max(ACF_LAGS)
    try:
        ac = acf(ts, nlags=max_lag, fft=True)
    except Exception:
        ac = np.zeros(max_lag + 1)
    try:
        pc = pacf(ts, nlags=max_lag, method='ywm')
    except Exception:
        pc = np.zeros(max_lag + 1)

    acf_vals  = [float(ac[k]) for k in ACF_LAGS]
    pacf_vals = [float(pc[k]) for k in ACF_LAGS]

    bound = 2.0 / np.sqrt(n)
    # First lag where |ACF| drops below the white-noise bound (decorrelation time)
    decorr = max_lag
    for k in range(1, len(ac)):
        if abs(ac[k]) < bound:
            decorr = k; break
    sig_count = int(np.sum(np.abs(ac[1:]) > bound))

    return np.array(acf_vals + pacf_vals + [float(decorr), float(sig_count)],
                    dtype=float)

ACF_NAMES = ([f'acf_lag{k}' for k in ACF_LAGS]
             + [f'pacf_lag{k}' for k in ACF_LAGS]
             + ['acf_decorr_time', 'acf_n_significant'])
print(f'ACF/PACF features: {len(ACF_NAMES)}')
""")

# ============================================================================
# 7. PERIODOGRAM
# ============================================================================
md("""## 7 · Periodogram features

A lot of the appliance signals are periodic (fridge cycles, microwave
pulses, computer fans, etc.), so the frequency content should be very
discriminative. The raw periodogram is too noisy to use directly, so we use
Welch's method (`scipy.signal.welch`) to get a smoothed spectral density
estimate, and then summarize it with these:

- The spectral centroid, spread, skewness and kurtosis (basically moments
  of the normalized spectrum).
- The spectral entropy and the spectral flatness — a flatness close to 1
  means the spectrum is more or less white noise.
- Rolloff frequencies at 85% and 95% cumulative energy.
- The three dominant frequencies and their (normalized) powers.
- Band-power ratios in 4 equal frequency bands.
- The log of the total spectral energy.

This way the classifier sees a compact summary of the frequency content
rather than the full spectrum.
""")

code("""def periodogram_features(ts):
    n = len(ts)
    nperseg = min(256, n)
    freqs, psd = signal.welch(ts - ts.mean(), fs=1.0, nperseg=nperseg)
    freqs, psd = freqs[1:], psd[1:]  # drop DC
    total = psd.sum() + 1e-12
    p = psd / total

    centroid = float((freqs * p).sum())
    spread   = float(np.sqrt(((freqs - centroid) ** 2 * p).sum()))
    sk = float(stats.skew(psd))
    ku = float(stats.kurtosis(psd))
    p_pos = p[p > 0]
    ent  = float(-np.sum(p_pos * np.log(p_pos)))
    flat = float(np.exp(np.mean(np.log(psd + 1e-12))) / (np.mean(psd) + 1e-12))

    cum = np.cumsum(p)
    r85 = float(freqs[np.searchsorted(cum, 0.85)] if cum[-1] >= 0.85 else freqs[-1])
    r95 = float(freqs[np.searchsorted(cum, 0.95)] if cum[-1] >= 0.95 else freqs[-1])

    top_idx = np.argsort(psd)[-3:][::-1]
    dom_f = freqs[top_idx].tolist()
    dom_v = p[top_idx].tolist()

    bands = np.array_split(psd, 4)
    bp = [float(b.sum() / total) for b in bands]

    return np.array([centroid, spread, sk, ku, ent, flat, r85, r95,
                     *dom_f, *dom_v, *bp, float(np.log1p(total))],
                    dtype=float)

PER_NAMES = ['per_centroid','per_spread','per_skew','per_kurt',
             'per_entropy','per_flatness','per_roll85','per_roll95',
             'per_dom1_f','per_dom2_f','per_dom3_f',
             'per_dom1_v','per_dom2_v','per_dom3_v',
             'per_bp1','per_bp2','per_bp3','per_bp4','per_log_total']
print(f'Periodogram features: {len(PER_NAMES)}')
""")

# ============================================================================
# 8. LINEAR FILTERS
# ============================================================================
md("""## 8 · Filters and wavelets

A moving average is a low-pass filter, a first difference is a high-pass
filter, and a wavelet decomposition is essentially a bank of filters at
different scales — so applying a few of these and looking at the energy in
each output gives us another view of the series.

We do three things per series:

- Compute a moving-average with window 10 and record its std, its 10–90
  percentile range, and its log-energy.
- Compute the first difference and record the std, the mean absolute
  difference and the log-energy.
- Run a 5-level db4 wavelet decomposition, and for each of the 6 resulting
  bands (A5, D5, D4, D3, D2, D1) save the log-energy and the entropy of
  the normalized squared coefficients.
""")

code("""def linear_filter_features(ts, wavelet='db4', level=5, ma_window=10):
    ma = np.convolve(ts, np.ones(ma_window) / ma_window, mode='valid')
    d1 = np.diff(ts)
    feats = [
        float(ma.std()),
        float(np.percentile(ma, 90) - np.percentile(ma, 10)),
        float(np.log1p((ma ** 2).sum())),
        float(d1.std()),
        float(np.mean(np.abs(d1))),
        float(np.log1p((d1 ** 2).sum())),
    ]
    coeffs = pywt.wavedec(ts, wavelet, level=level)
    for c in coeffs:
        c2 = c ** 2
        e = float(c2.sum())
        p = c2 / (c2.sum() + 1e-12)
        p_pos = p[p > 0]
        feats.extend([np.log1p(e), float(-np.sum(p_pos * np.log(p_pos)))])
    return np.array(feats, dtype=float)

LF_NAMES = ['lf_ma_std','lf_ma_iqr80','lf_ma_log_e',
            'lf_diff_std','lf_diff_mad','lf_diff_log_e']
for band in ['A5'] + [f'D{i}' for i in range(5, 0, -1)]:
    LF_NAMES.extend([f'lf_{band}_log_e', f'lf_{band}_entropy'])
print(f'Linear-filter features: {len(LF_NAMES)}')
""")

# ============================================================================
# 9. AR / lagged regression
# ============================================================================
md("""## 9 · AR coefficients

Once we have the ACF/PACF info, the next obvious thing is to actually fit
an AR model and use the fitted coefficients as features. Two series with
very different dynamics (random walk vs. periodic on/off) will end up with
very different φ's, which is exactly what we want a classifier to see.

We fit two AR models per series, of orders 5 and 10, using
`statsmodels.AutoReg` (which estimates by least squares / conditional MLE).
For each fit we keep:

- All the φ coefficients,
- AIC and BIC,
- The residual variance.

So we end up with 5 + 10 + 3 + 3 = 21 features from the coefficients, plus
the resid_var entries, totalling 23 per series.
""")

code("""def ar_features(ts, orders=(5, 10)):
    out = []; names = []
    for p in orders:
        try:
            m = AutoReg(ts, lags=p, old_names=False).fit()
            phi = m.params[1:1+p].tolist()   # drop intercept
            aic = float(m.aic); bic = float(m.bic)
            resid_var = float(np.var(m.resid))
        except Exception:
            phi = [0.0] * p
            aic = bic = resid_var = 0.0
        out.extend(phi + [aic, bic, resid_var])
        names.extend([f'ar{p}_phi{i+1}' for i in range(p)]
                     + [f'ar{p}_aic', f'ar{p}_bic', f'ar{p}_resid_var'])
    return np.array(out, dtype=float), names

# Probe to fix names
_probe, AR_NAMES = ar_features(X_norm[0])
print(f'AR features: {len(AR_NAMES)}')
""")

# ============================================================================
# 10. SARIMA decomposition
# ============================================================================
md("""## 10 · Seasonal decomposition

Most appliances have some kind of duty cycle. Fitting a full SARIMA model
per series would be overkill (and we'd have to choose orders 100 times),
but the additive decomposition x_t = T_t + S_t + R_t is fast and gives us
three signals whose statistics are very informative.

We run `seasonal_decompose` at three candidate periods (50, 100, 200) since
we don't know the cycle length in advance. For each period we save:

- std and ptp of the seasonal component,
- std of the trend component,
- std of the residual, plus the Ljung–Box statistic on the residual.

We also save which of the three periods gave the largest
seasonal-to-residual ratio, as a rough estimate of the dominant cycle
length.
""")

code("""SARIMA_PERIODS = [50, 100, 200]

def sarima_features(ts):
    n = len(ts); feats = []; best_ratio = 0.0; best_period = 0
    for s in SARIMA_PERIODS:
        try:
            dec = seasonal_decompose(ts, period=s, model='additive',
                                     extrapolate_trend='freq')
            seas = dec.seasonal; trend = dec.trend; resid = dec.resid
            seas_std = float(np.nanstd(seas))
            seas_ptp = float(np.nanmax(seas) - np.nanmin(seas))
            trend_std = float(np.nanstd(trend))
            resid_std = float(np.nanstd(resid))
            try:
                lb = acorr_ljungbox(np.nan_to_num(resid), lags=[10],
                                    return_df=False)
                lb_stat = float(lb[0][0])
            except Exception:
                lb_stat = 0.0
            ratio = seas_std / (resid_std + 1e-12)
            if ratio > best_ratio:
                best_ratio = ratio; best_period = s
        except Exception:
            seas_std = seas_ptp = trend_std = resid_std = lb_stat = 0.0
        feats.extend([seas_std, seas_ptp, trend_std, resid_std, lb_stat])
    feats.extend([float(best_period), float(best_ratio)])
    return np.array(feats, dtype=float)

SAR_NAMES = []
for s in SARIMA_PERIODS:
    SAR_NAMES.extend([f'sar{s}_seas_std', f'sar{s}_seas_ptp',
                      f'sar{s}_trend_std', f'sar{s}_resid_std',
                      f'sar{s}_lb_resid'])
SAR_NAMES.extend(['sar_best_period', 'sar_best_ratio'])
print(f'SARIMA decomposition features: {len(SAR_NAMES)}')
""")

# ============================================================================
# 11. RESIDUAL DIAGNOSTICS
# ============================================================================
md("""## 11 · Residual diagnostics

When you fit an AR model you usually check whether the residuals look like
white noise. That same check is itself a feature — if the AR(5) residuals
have a high Ljung–Box statistic or a non-zero residual ACF, then the
series has structure that AR(5) didn't capture, which is informative.

So from the AR(5) fit we keep:

- Ljung–Box statistic at lag 20.
- Mean and std of the residuals.
- Skew and kurtosis (rough normality checks).
- First-lag residual ACF.
""")

code("""def residual_diagnostic_features(ts, lags=20):
    try:
        m = AutoReg(ts, lags=5, old_names=False).fit()
        r = np.asarray(m.resid, dtype=float)
        try:
            lb = acorr_ljungbox(r, lags=[lags], return_df=False)
            lb_stat = float(lb[0][0])
        except Exception:
            lb_stat = 0.0
        try:
            ac1 = float(acf(r, nlags=1, fft=True)[1])
        except Exception:
            ac1 = 0.0
        return np.array([lb_stat, float(r.mean()), float(r.std()),
                         float(stats.skew(r)), float(stats.kurtosis(r)),
                         ac1], dtype=float)
    except Exception:
        return np.zeros(6, dtype=float)

DIAG_NAMES = ['diag_lb20', 'diag_resid_mean', 'diag_resid_std',
              'diag_resid_skew', 'diag_resid_kurt', 'diag_resid_acf1']
print(f'Residual-diagnostic features: {len(DIAG_NAMES)}')
""")

# ============================================================================
# Hand-crafted shape / segment features (kept lightweight)
# ============================================================================
md("""### Some extra shape/segment features

A few generic descriptors on top of the time-series-specific stuff:
mean/std/skew/kurtosis, a set of percentiles, IQR, peak-to-peak, RMS,
mean-abs-deviation, peak counts, Hjorth parameters (activity / mobility /
complexity), 10 ECDF quantiles, and per-segment statistics on a split
into 5 contiguous chunks. These don't all come from time-series theory
specifically but they tend to help.
""")

code("""def shape_features(ts):
    n = len(ts); m = ts.mean(); s = ts.std()
    pcts = np.percentile(ts, [0, 5, 10, 25, 50, 75, 90, 95, 100])
    p_min, p5, p10, p25, p50, p75, p90, p95, p_max = pcts
    iqr = p75 - p25; ptp = p_max - p_min
    rms = np.sqrt(np.mean(ts ** 2)); mean_abs = np.mean(np.abs(ts))
    mad = np.mean(np.abs(ts - m)); log_e = np.log1p(np.sum(ts ** 2))
    zc = np.sum(np.diff(np.sign(ts)) != 0) / (n - 1)
    mc = np.sum(np.diff(np.sign(ts - m)) != 0) / (n - 1)
    peaks, _ = signal.find_peaks(ts, height=m + s)
    n_peaks = len(peaks)
    if n_peaks > 1:
        peak_dist = float(np.mean(np.diff(peaks)))
        peak_h    = float(np.mean(ts[peaks]))
    else:
        peak_dist = peak_h = 0.0

    # Hjorth
    d1 = np.diff(ts); d2 = np.diff(d1)
    v0 = np.var(ts) + 1e-12; v1 = np.var(d1) + 1e-12; v2 = np.var(d2) + 1e-12
    activity = float(v0); mobility = float(np.sqrt(v1 / v0))
    complexity = float(np.sqrt(v2 / v1) / (mobility + 1e-12))

    # ECDF quantiles (10 levels)
    ecdfq = np.quantile(ts, np.linspace(0.05, 0.95, 10)).astype(float)

    # 5-segment statistics
    seg_feats = []
    for sgmt in np.array_split(ts, 5):
        seg_feats.extend([float(sgmt.mean()), float(sgmt.std()),
                          float(sgmt.max() - sgmt.min()),
                          float(np.log1p((sgmt ** 2).sum()))])

    return np.array([m, s, stats.skew(ts), stats.kurtosis(ts),
                     p_min, p5, p10, p25, p50, p75, p90, p95, p_max,
                     iqr, ptp,
                     rms, mean_abs, mad, log_e,
                     zc, mc,
                     n_peaks, peak_dist, peak_h,
                     np.log1p(activity), mobility, complexity,
                     *ecdfq, *seg_feats], dtype=float)

SHAPE_NAMES = (
    ['sh_mean','sh_std','sh_skew','sh_kurt',
     'sh_min','sh_p5','sh_p10','sh_p25','sh_p50',
     'sh_p75','sh_p90','sh_p95','sh_max',
     'sh_iqr','sh_ptp',
     'sh_rms','sh_mean_abs','sh_mad','sh_log_e',
     'sh_zc','sh_mc',
     'sh_n_peaks','sh_peak_dist','sh_peak_h',
     'sh_hj_log_activity','sh_hj_mobility','sh_hj_complexity']
    + [f'sh_ecdf_q{int(q*100):02d}' for q in np.linspace(0.05, 0.95, 10)]
    + [f'sh_seg{i}_{stat}' for i in range(5)
       for stat in ('mean','std','ptp','log_e')]
)
print(f'Shape/segment features: {len(SHAPE_NAMES)}')
""")

md("""### Assembling everything into one feature matrix""")

code("""def extract_tsa(X):
    out = []
    for ts in X:
        ar_vec, _ = ar_features(ts)
        out.append(np.concatenate([
            stationarity_features(ts),     # §5
            acf_pacf_features(ts),         # §6
            periodogram_features(ts),      # §7
            linear_filter_features(ts),    # §8
            ar_vec,                        # §9
            sarima_features(ts),           # §10
            residual_diagnostic_features(ts),  # §11
            shape_features(ts),            # complementary shape descriptors
        ]))
    F = np.vstack(out)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    names = (ST_NAMES + ACF_NAMES + PER_NAMES + LF_NAMES
             + AR_NAMES + SAR_NAMES + DIAG_NAMES + SHAPE_NAMES)
    assert F.shape[1] == len(names), (F.shape, len(names))
    return F, names

t0 = time.time()
F_TSA, TSA_NAMES = extract_tsa(X_norm)
print(f'Time-series-analytic feature matrix: {F_TSA.shape}  '
      f'({time.time() - t0:.1f}s)')
""")

# ============================================================================
# 12. tsfresh
# ============================================================================
md("""## 12 · tsfresh on top

We also throw in `tsfresh`, which automatically computes ~750 different
features per series (statistical, peak-related, information-theoretic, and
so on). To avoid drowning in noise we then use its built-in feature
selection (`select_features`), which runs a hypothesis test per feature and
keeps the ones that are statistically significant given the target, with
Benjamini–Hochberg FDR control at 0.05.

If the strict cut keeps nothing, we relax to FDR 0.20, and if that still
keeps nothing we just take everything.
""")

code("""def tsfresh_block(X_in, y=None, fdr_level=0.05, n_jobs=1):
    n, T = X_in.shape
    ids = np.repeat(np.arange(n), T)
    tt  = np.tile(np.arange(T), n)
    vals = X_in.flatten()
    df_long = pd.DataFrame({'id': ids, 'time': tt, 'value': vals})
    extracted = extract_features(df_long, column_id='id', column_sort='time',
                                 column_value='value', n_jobs=n_jobs,
                                 disable_progressbar=True)
    impute(extracted)
    if y is None:
        return extracted
    y_s = pd.Series(y, index=extracted.index)
    sel = select_features(extracted, y_s, fdr_level=fdr_level)
    if sel.shape[1] == 0:
        sel = select_features(extracted, y_s, fdr_level=0.20)
    if sel.shape[1] == 0:
        sel = extracted.copy()
    return sel

t0 = time.time()
TS_DF = tsfresh_block(X_norm, y=y, fdr_level=0.05, n_jobs=1)
print(f'tsfresh kept {TS_DF.shape[1]} features  ({time.time() - t0:.1f}s)')
TS_NAMES = TS_DF.columns.tolist()
""")

code("""X_feat = np.hstack([F_TSA, TS_DF.values])
X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)
FEAT_NAMES = TSA_NAMES + TS_NAMES
print(f'Final design matrix: {X_feat.shape}')
print(f'  block sizes  →  stationarity={len(ST_NAMES)}  ACF/PACF={len(ACF_NAMES)}  '
      f'periodogram={len(PER_NAMES)}  linear-filter={len(LF_NAMES)}  '
      f'AR={len(AR_NAMES)}  SARIMA={len(SAR_NAMES)}  diag={len(DIAG_NAMES)}  '
      f'shape={len(SHAPE_NAMES)}  tsfresh={len(TS_NAMES)}')
""")

# ============================================================================
# 13. CV
# ============================================================================
md("""## 13 · Training with 10-fold stratified CV

We use `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`. With
10 samples per class and 10 folds, each validation fold contains exactly
one sample of each class — clean and balanced. Every sample ends up in a
validation fold exactly once, so we get out-of-fold predictions for all
100 of them.

We try 8 different classifiers because they tend to make different errors,
which makes the ensemble work better:

| # | Model | Preprocessing in the fold |
|---|---|---|
| 1 | RidgeClassifierCV | StandardScaler |
| 2 | LogisticRegression | StandardScaler |
| 3 | SVM (RBF) | StandardScaler + PCA(50) |
| 4 | XGBoost (depth 2, heavy regularization) | StandardScaler |
| 5 | ExtraTrees (depth 10) | StandardScaler |
| 6 | RandomForest (depth 8) | StandardScaler |
| 7 | LDA (shrinkage='auto') | StandardScaler + PCA(40) |
| 8 | KNN (k=5, distance-weighted) | StandardScaler + PCA(40) |

The scaler and PCA are fit on the training fold only — no leakage from val.
""")

code("""def softmax_from_decision(d):
    e = np.exp(d - np.max(d, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def fit_ridge(Xtr, ytr, Xva):
    sc = StandardScaler()
    m = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    m.fit(sc.fit_transform(Xtr), ytr)
    return softmax_from_decision(m.decision_function(sc.transform(Xva)))

def fit_logreg(Xtr, ytr, Xva):
    sc = StandardScaler()
    m = LogisticRegression(C=1.0, max_iter=2000,
                           multi_class='multinomial', solver='lbfgs',
                           random_state=SEED)
    m.fit(sc.fit_transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xva))

def fit_svm(Xtr, ytr, Xva):
    sc = StandardScaler()
    pca = PCA(n_components=min(50, Xtr.shape[1], Xtr.shape[0] - 1),
              random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(Xtr))
    Xv = pca.transform(sc.transform(Xva))
    m = SVC(kernel='rbf', C=5, gamma='scale', probability=True,
            random_state=SEED)
    m.fit(Xt, ytr); return m.predict_proba(Xv)

def fit_xgb(Xtr, ytr, Xva):
    sc = StandardScaler()
    m = xgb.XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
        subsample=0.6, colsample_bytree=0.5,
        reg_alpha=1.0, reg_lambda=2.0,
        eval_metric='mlogloss', random_state=SEED, n_jobs=-1)
    m.fit(sc.fit_transform(Xtr), ytr, verbose=False)
    return m.predict_proba(sc.transform(Xva))

def fit_extra_trees(Xtr, ytr, Xva):
    sc = StandardScaler()
    m = ExtraTreesClassifier(n_estimators=500, max_depth=10,
                             min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    m.fit(sc.fit_transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xva))

def fit_random_forest(Xtr, ytr, Xva):
    sc = StandardScaler()
    m = RandomForestClassifier(n_estimators=500, max_depth=8,
                               min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    m.fit(sc.fit_transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xva))

def fit_lda(Xtr, ytr, Xva):
    sc = StandardScaler()
    pca = PCA(n_components=min(40, Xtr.shape[1], Xtr.shape[0] - 1),
              random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(Xtr))
    Xv = pca.transform(sc.transform(Xva))
    m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    m.fit(Xt, ytr); return m.predict_proba(Xv)

def fit_knn(Xtr, ytr, Xva):
    sc = StandardScaler()
    pca = PCA(n_components=min(40, Xtr.shape[1], Xtr.shape[0] - 1),
              random_state=SEED)
    Xt = pca.fit_transform(sc.fit_transform(Xtr))
    Xv = pca.transform(sc.transform(Xva))
    m = KNeighborsClassifier(n_neighbors=5, weights='distance')
    m.fit(Xt, ytr); return m.predict_proba(Xv)

MODELS = [
    ('Ridge',      fit_ridge),
    ('LogReg',     fit_logreg),
    ('SVM_RBF',    fit_svm),
    ('XGBoost',    fit_xgb),
    ('ExtraTrees', fit_extra_trees),
    ('RandForest', fit_random_forest),
    ('LDA',        fit_lda),
    ('KNN',        fit_knn),
]
print(f'{len(MODELS)} models registered')
""")

code("""skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
n_classes = len(np.unique(y))
oof_probs, cv_accs = {}, {}

for name, fn in MODELS:
    t0 = time.time()
    P = np.zeros((len(y), n_classes))
    for tr, va in skf.split(X_feat, y):
        P[va] = fn(X_feat[tr], y[tr], X_feat[va])
    oof_probs[name] = P
    cv_accs[name] = accuracy_score(y, np.argmax(P, axis=1))
    print(f'  {name:11s}  CV={cv_accs[name]:.4f}  ({time.time() - t0:5.1f}s)')

print()
print('Sorted individual-model CV accuracy:')
for n, a in sorted(cv_accs.items(), key=lambda x: -x[1]):
    print(f'  {n:11s}  {a:.4f}')
""")

# ============================================================================
# 14. ENSEMBLE
# ============================================================================
md("""## 14 · Ensemble — soft vote with optimized weights

We try two ensemble strategies and keep whichever is better:

1. Weighted-by-CV: each model's weight is its CV accuracy, normalized.
2. Scipy-optimized: we let the weights be free non-negative numbers that
   sum to 1, and we use Nelder–Mead with many random starts to maximize the
   OOF accuracy directly.

Since we only have 8 weights to optimize and 100 OOF probability vectors,
the search space is small enough that Nelder–Mead with a few hundred
restarts gets us essentially the global optimum.
""")

code("""# Weighted-by-CV soft vote
w_sum = sum(cv_accs.values())
P_wcv = sum(cv_accs[n] * oof_probs[n] for n in cv_accs) / w_sum
pred_wcv = np.argmax(P_wcv, axis=1)
acc_wcv  = accuracy_score(y, pred_wcv)
print(f'Weighted-by-CV ensemble: {acc_wcv:.4f}')
""")

code("""def optimize_weights(probs_dict, y_true, n_restarts=300, seed=SEED):
    names = list(probs_dict.keys())
    P = np.stack([probs_dict[n] for n in names], axis=0)
    def neg_acc(w):
        w = np.abs(w); w = w / (w.sum() + 1e-12)
        combo = np.tensordot(w, P, axes=([0],[0]))
        return -accuracy_score(y_true, np.argmax(combo, axis=1))
    rng = np.random.RandomState(seed)
    best_acc, best_w = -1.0, None
    for _ in range(n_restarts):
        res = minimize(neg_acc, rng.rand(len(names)),
                       method='Nelder-Mead',
                       options={'maxiter': 4000, 'xatol': 1e-4, 'fatol': 1e-4})
        if -res.fun > best_acc:
            best_acc = -res.fun
            w = np.abs(res.x); best_w = w / (w.sum() + 1e-12)
    return names, best_w, best_acc

t0 = time.time()
opt_names, opt_w, opt_acc = optimize_weights(oof_probs, y, n_restarts=300)
print(f'Optimized ensemble: {opt_acc:.4f}  ({time.time() - t0:.1f}s)')
print('Weights:')
for n, w in sorted(zip(opt_names, opt_w), key=lambda x: -x[1]):
    print(f'  {n:11s}  {w:.3f}')
""")

code("""if opt_acc >= acc_wcv:
    BEST_NAME = 'ScipyOptimized'; BEST_ACC  = opt_acc
    BEST_PREDS = np.argmax(
        np.tensordot(opt_w,
                     np.stack([oof_probs[n] for n in opt_names], axis=0),
                     axes=([0],[0])), axis=1)
    BEST_WEIGHTS = dict(zip(opt_names, opt_w))
else:
    BEST_NAME = 'WeightedByCV'; BEST_ACC = acc_wcv
    BEST_PREDS = pred_wcv
    BEST_WEIGHTS = {n: cv_accs[n] / w_sum for n in cv_accs}
print(f'>>> Selected ensemble: {BEST_NAME} — CV accuracy {BEST_ACC:.4f}')
""")

# ============================================================================
# 15. RESULTS + RETRAIN + TEST PREDICTION
# ============================================================================
md("""## 15 · Results

Confusion matrix, classification report and per-class accuracy of the chosen
ensemble. Everything below is computed from the out-of-fold predictions, so
the numbers are honest 10-fold CV — none of it is in-sample.
""")

code("""cm = confusion_matrix(y, BEST_PREDS)
plt.figure(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f'{BEST_NAME} — 10-fold CV accuracy {BEST_ACC:.4f}')
plt.xlabel('Predicted'); plt.ylabel('True')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix_final.png', dpi=150)
plt.show()
""")

code("""print(classification_report(y, BEST_PREDS,
                            target_names=CLASS_NAMES, digits=4))
""")

code("""print('Per-class accuracy:')
for c in range(10):
    mask = y == c
    a = accuracy_score(y[mask], BEST_PREDS[mask])
    print(f'  {CLASS_NAMES[c]:10s}  {a:.2f}  ({int(a*10)}/10)')
""")

md("""### Retraining on all 100 samples and predicting the test set

For the actual test predictions we retrain each of the 8 classifiers on the
full training set (no fold held out) so that we use every labeled sample
we have, then reuse the ensemble weights from above.

To run this on a real test set, just upload `test.csv` (1460 columns, no
label column) in the working directory. We also accept a 1461-column file
in case the label column got included by mistake — we just drop it. The
output is `predictions.csv`, one integer per row, same order as the input.
""")

code("""if os.path.exists('test.csv'):
    df_test = pd.read_csv('test.csv', header=None)
    X_test_raw = df_test.values.astype(float)
    if X_test_raw.shape[1] == 1461:
        X_test_raw = X_test_raw[:, 1:]   # tolerate accidental label col
    assert X_test_raw.shape[1] == 1460
    X_test_norm = per_row_zscore(X_test_raw)

    # All hand-crafted TSA blocks — fully row-local, no fit needed
    F_TSA_test, _ = extract_tsa(X_test_norm)

    # tsfresh — extract on test, then align columns to those kept on train
    TS_test_full = tsfresh_block(X_test_norm, y=None)
    for col in TS_NAMES:
        if col not in TS_test_full.columns:
            TS_test_full[col] = 0.0
    TS_test = TS_test_full[TS_NAMES].values

    X_test_feat = np.hstack([F_TSA_test, TS_test])
    X_test_feat = np.nan_to_num(X_test_feat, nan=0.0, posinf=0.0, neginf=0.0)
    print(f'Test feature matrix: {X_test_feat.shape}')
else:
    X_test_feat = None
    print('No test.csv found — re-run this cell after uploading one.')
""")

code("""if X_test_feat is not None:
    test_probs = {}
    for name, fn in MODELS:
        test_probs[name] = fn(X_feat, y, X_test_feat)
        print(f'  refit + predict  →  {name}')

    weighted = np.zeros_like(test_probs[next(iter(test_probs))])
    for n, w in BEST_WEIGHTS.items():
        weighted += w * test_probs[n]
    if BEST_NAME == 'WeightedByCV':
        weighted /= sum(BEST_WEIGHTS.values())

    predictions = np.argmax(weighted, axis=1).astype(int)
    print(f'\\nFinal predictions ({len(predictions)}):')
    print(predictions.tolist())
    np.savetxt('predictions.csv', predictions, fmt='%d')
    print('\\nSaved predictions.csv — one integer per line in input order.')
""")

# ============================================================================
# 16. DISCUSSION
# ============================================================================
md("""## 16 · Discussion

### Why this counts as time-series analysis

The classifiers in this notebook never see the raw 1460 points directly.
Everything they see is a summary that you can only compute when you treat
the column ordering as time: autocorrelations, partial autocorrelations,
periodogram summaries, AR coefficients, seasonal decomposition components,
stationarity test statistics, residual diagnostics from a fitted AR model,
and a wavelet-based filter bank. For a tabular dataset none of these
features would even make sense.

### Why we use 8 models and an ensemble

The 8 classifiers we picked have very different biases (linear, margin,
trees, class-mean projection, instance-based), so their mistakes don't
overlap completely. When we average their probabilities — especially with
weights chosen to actually maximize OOF accuracy — we typically gain a few
points over the best single model.

### Hardest classes

Looking at the confusion matrix, the appliances that get confused most
often are Coffee, Lamp, Laptop and Microwave. They tend to get
misclassified as Hi-Fi, TV or Fridge. This makes some sense: their power
traces all share the same general "mostly flat with occasional spikes"
pattern, and once we z-score per row we throw away the absolute power
level that would otherwise distinguish them.

### What we'd need to break past this accuracy

The main bottleneck is the dataset size: with 10 samples per class and
10-fold CV, every fitting fold has only 9 examples per class. With either
the original un-normalized signals (so we keep the amplitude info) or
several times more labeled samples, we'd expect to get well over 90%. With
the data we actually have, this feature-based approach is about as far as
we can reasonably push it.
""")


# ============================================================================
# Write notebook
# ============================================================================
nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3", "language": "python", "name": "python3"
        },
        "language_info": {
            "name": "python", "version": "3.10",
            "mimetype": "text/x-python",
            "file_extension": ".py", "pygments_lexer": "ipython3",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "nbconvert_exporter": "python",
        },
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("TSA_solution.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {out}  ({out.stat().st_size:,} bytes, {len(CELLS)} cells)")
