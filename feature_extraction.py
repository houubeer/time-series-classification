"""
Feature extraction for TSA appliance classification.

Three feature families are computed per time series:

  1. Time-domain statistical / shape features  (~35 features)
       moments, percentiles, energy, peak structure, autocorrelation,
       linear trend, derivatives, run-length, entropy.

  2. Frequency-domain features                  (~22 features)
       spectral moments, entropy, flatness, rolloff, dominant frequencies,
       band-power ratios.

  3. Wavelet (DWT db4, 5 levels) features        (~12 features)
       energy and entropy per detail level.

All extractors are pure numpy/scipy so the same code runs locally and on
Google Colab. The output is a single (n_samples, n_features) array with
column names returned as a list, ready for sklearn StandardScaler.
"""
import numpy as np
from scipy import stats, signal
from scipy.fft import rfft, rfftfreq
import pywt


# --------------------------------------------------------------------------
# 1. Time-domain statistical / shape features
# --------------------------------------------------------------------------
def _time_domain_features(ts):
    """Compute ~35 hand-crafted statistical features for a single 1D series."""
    n = len(ts)
    mean = ts.mean()
    std = ts.std()
    # Guard against constant series (z-score normalization should prevent this).
    eps = 1e-12

    # Moments
    sk = stats.skew(ts)
    ku = stats.kurtosis(ts)

    # Order statistics / percentiles
    p_min, p5, p10, p25, p50, p75, p90, p95, p_max = np.percentile(
        ts, [0, 5, 10, 25, 50, 75, 90, 95, 100]
    )
    iqr = p75 - p25
    ptp = p_max - p_min

    # Energy / magnitude
    rms = np.sqrt(np.mean(ts ** 2))
    mean_abs = np.mean(np.abs(ts))
    mean_abs_dev = np.mean(np.abs(ts - mean))
    log_energy = np.log1p(np.sum(ts ** 2))

    # Shape: crossings
    zero_cross = np.sum(np.diff(np.sign(ts)) != 0) / (n - 1)
    mean_cross = np.sum(np.diff(np.sign(ts - mean)) != 0) / (n - 1)

    # Peaks (positive spikes above 1 sigma)
    peaks, _ = signal.find_peaks(ts, height=mean + std)
    n_peaks = len(peaks)
    if n_peaks > 1:
        peak_dist_mean = float(np.mean(np.diff(peaks)))
        peak_dist_std = float(np.std(np.diff(peaks)))
        peak_height_mean = float(np.mean(ts[peaks]))
    else:
        peak_dist_mean = peak_dist_std = peak_height_mean = 0.0

    # Autocorrelation at chosen lags
    def autocorr(lag):
        if lag >= n:
            return 0.0
        a = ts[:-lag] - mean
        b = ts[lag:] - mean
        denom = (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())) + eps
        return float((a * b).sum() / denom)

    ac1, ac10, ac50, ac100 = (autocorr(l) for l in (1, 10, 50, 100))

    # Linear trend (slope of polyfit deg 1)
    slope = float(np.polyfit(np.arange(n), ts, 1)[0])

    # First & second differences
    d1 = np.diff(ts)
    d2 = np.diff(d1)
    mad1 = float(np.mean(np.abs(d1)))
    mad2 = float(np.mean(np.abs(d2)))
    var_d1 = float(np.var(d1))

    # Run-length above mean (relative)
    above = (ts > mean).astype(int)
    transitions = np.where(np.diff(above) != 0)[0]
    if len(transitions) > 0:
        runs = np.diff(np.concatenate([[0], transitions + 1, [n]]))
        run_mean = float(runs.mean())
        run_max = float(runs.max())
    else:
        run_mean = float(n)
        run_max = float(n)

    # Shannon entropy of binned values
    hist, _ = np.histogram(ts, bins=20)
    p = hist / (hist.sum() + eps)
    p = p[p > 0]
    sh_entropy = float(-np.sum(p * np.log(p)))

    return np.array([
        mean, std, sk, ku,
        p_min, p5, p10, p25, p50, p75, p90, p95, p_max,
        iqr, ptp,
        rms, mean_abs, mean_abs_dev, log_energy,
        zero_cross, mean_cross,
        n_peaks, peak_dist_mean, peak_dist_std, peak_height_mean,
        ac1, ac10, ac50, ac100,
        slope,
        mad1, mad2, var_d1,
        run_mean, run_max,
        sh_entropy,
    ], dtype=float)


_TIME_DOMAIN_NAMES = [
    "td_mean", "td_std", "td_skew", "td_kurt",
    "td_min", "td_p5", "td_p10", "td_p25", "td_p50",
    "td_p75", "td_p90", "td_p95", "td_max",
    "td_iqr", "td_ptp",
    "td_rms", "td_mean_abs", "td_mean_abs_dev", "td_log_energy",
    "td_zero_cross", "td_mean_cross",
    "td_n_peaks", "td_peak_dist_mean", "td_peak_dist_std", "td_peak_height_mean",
    "td_ac1", "td_ac10", "td_ac50", "td_ac100",
    "td_slope",
    "td_mad1", "td_mad2", "td_var_d1",
    "td_run_mean", "td_run_max",
    "td_sh_entropy",
]


# --------------------------------------------------------------------------
# 2. Frequency-domain features (rFFT magnitude spectrum)
# --------------------------------------------------------------------------
def _frequency_domain_features(ts, fs=1.0):
    """Compute ~22 spectral features from the magnitude rFFT."""
    n = len(ts)
    spec = np.abs(rfft(ts - ts.mean()))
    freqs = rfftfreq(n, d=1.0 / fs)
    # Skip DC bin for stability
    spec = spec[1:]
    freqs = freqs[1:]
    total = spec.sum() + 1e-12
    p = spec / total

    # Spectral moments
    centroid = float((freqs * p).sum())
    spread = float(np.sqrt(((freqs - centroid) ** 2 * p).sum()))
    sk = float(stats.skew(spec))
    ku = float(stats.kurtosis(spec))

    # Spectral entropy
    p_pos = p[p > 0]
    entropy = float(-np.sum(p_pos * np.log(p_pos)))

    # Spectral flatness (geometric mean / arithmetic mean of magnitudes)
    flat = float(np.exp(np.mean(np.log(spec + 1e-12))) / (np.mean(spec) + 1e-12))

    # Rolloff (frequency below which X% of energy lies)
    cum = np.cumsum(p)
    roll85 = float(freqs[np.searchsorted(cum, 0.85)] if cum[-1] >= 0.85 else freqs[-1])
    roll95 = float(freqs[np.searchsorted(cum, 0.95)] if cum[-1] >= 0.95 else freqs[-1])

    # Dominant frequencies (top 3 bin indices and their values)
    top_idx = np.argsort(spec)[-3:][::-1]
    dom1_f, dom2_f, dom3_f = (float(freqs[i]) for i in top_idx)
    dom1_v, dom2_v, dom3_v = (float(p[i]) for i in top_idx)

    # Band power ratios (split spectrum into 4 equal-width bands by index)
    bands = np.array_split(spec, 4)
    band_pwr = np.array([b.sum() for b in bands])
    band_ratio = band_pwr / (total + 1e-12)
    bp1, bp2, bp3, bp4 = band_ratio.tolist()

    log_total = float(np.log1p(total))

    return np.array([
        centroid, spread, sk, ku,
        entropy, flat,
        roll85, roll95,
        dom1_f, dom2_f, dom3_f,
        dom1_v, dom2_v, dom3_v,
        bp1, bp2, bp3, bp4,
        log_total,
    ], dtype=float)


_FREQ_DOMAIN_NAMES = [
    "fd_centroid", "fd_spread", "fd_skew", "fd_kurt",
    "fd_entropy", "fd_flatness",
    "fd_roll85", "fd_roll95",
    "fd_dom1_f", "fd_dom2_f", "fd_dom3_f",
    "fd_dom1_v", "fd_dom2_v", "fd_dom3_v",
    "fd_bp1", "fd_bp2", "fd_bp3", "fd_bp4",
    "fd_log_total",
]


# --------------------------------------------------------------------------
# 2b. Hjorth + ECDF + segment features
# --------------------------------------------------------------------------
def _hjorth_features(ts):
    """Hjorth activity / mobility / complexity — classic EEG-style features."""
    d1 = np.diff(ts)
    d2 = np.diff(d1)
    v0 = np.var(ts) + 1e-12
    v1 = np.var(d1) + 1e-12
    v2 = np.var(d2) + 1e-12
    activity = float(v0)
    mobility = float(np.sqrt(v1 / v0))
    complexity = float(np.sqrt(v2 / v1) / (mobility + 1e-12))
    return np.array([np.log1p(activity), mobility, complexity], dtype=float)


_HJORTH_NAMES = ["hj_log_activity", "hj_mobility", "hj_complexity"]


def _ecdf_features(ts, n_points=10):
    """Sample the empirical CDF at n_points evenly-spaced quantile levels."""
    qs = np.linspace(0.05, 0.95, n_points)
    return np.quantile(ts, qs).astype(float)


def _ecdf_names(n_points=10):
    qs = np.linspace(0.05, 0.95, n_points)
    return [f"ecdf_q{int(q*100):02d}" for q in qs]


def _segment_features(ts, n_segments=5):
    """
    Split the series into n_segments equal windows and compute
    (mean, std, ptp, max, energy) per segment — total = 5 * n_segments features.
    Captures *where* in time the energy / variation concentrates.
    """
    segs = np.array_split(ts, n_segments)
    feats = []
    for s in segs:
        feats.extend([
            float(s.mean()),
            float(s.std()),
            float(s.max() - s.min()),
            float(s.max()),
            float(np.log1p((s ** 2).sum())),
        ])
    return np.array(feats, dtype=float)


def _segment_names(n_segments=5):
    names = []
    for i in range(n_segments):
        for stat in ("mean", "std", "ptp", "max", "log_e"):
            names.append(f"seg{i}_{stat}")
    return names


# --------------------------------------------------------------------------
# 3. Wavelet (DWT) features
# --------------------------------------------------------------------------
def _wavelet_features(ts, wavelet="db4", level=5):
    """Energy and entropy per DWT detail level + approximation."""
    coeffs = pywt.wavedec(ts, wavelet, level=level)
    # coeffs[0] = cAn (approx), coeffs[1..] = cDn..cD1
    out = []
    for c in coeffs:
        c2 = c ** 2
        e = float(c2.sum())
        # Shannon entropy of normalized squared coeffs
        p = c2 / (c2.sum() + 1e-12)
        p_pos = p[p > 0]
        ent = float(-np.sum(p_pos * np.log(p_pos)))
        out.extend([np.log1p(e), ent])
    return np.array(out, dtype=float)


def _wavelet_names(level=5):
    names = []
    bands = ["A%d" % level] + ["D%d" % i for i in range(level, 0, -1)]
    for b in bands:
        names.append(f"wv_{b}_log_energy")
        names.append(f"wv_{b}_entropy")
    return names


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def extract_handcrafted_features(X):
    """
    X : (n_samples, n_timesteps) float array.
    Returns
    -------
    feats : (n_samples, n_features) float array
    names : list[str] of length n_features
    """
    rows = []
    for ts in X:
        td = _time_domain_features(ts)
        fd = _frequency_domain_features(ts)
        hj = _hjorth_features(ts)
        ec = _ecdf_features(ts)
        sg = _segment_features(ts)
        wv = _wavelet_features(ts)
        rows.append(np.concatenate([td, fd, hj, ec, sg, wv]))
    feats = np.vstack(rows)
    names = (
        _TIME_DOMAIN_NAMES + _FREQ_DOMAIN_NAMES + _HJORTH_NAMES
        + _ecdf_names() + _segment_names() + _wavelet_names()
    )
    # Guard rails: any non-finite cell becomes 0 — Ridge / XGB can't read NaN/Inf.
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, names


def extract_tsfresh_features(X_norm, y=None, fdr_level=0.05, n_jobs=1):
    """
    Extract tsfresh features (all defaults) on the long-format dataframe,
    impute NaN/Inf, and — if labels y are provided — apply BH-corrected
    statistical selection at the given FDR.

    Parameters
    ----------
    X_norm : (n_samples, n_timesteps) per-row z-scored series
    y      : optional (n_samples,) label vector. If None, returns all features
             (used at test time where labels do not exist).
    fdr_level : FDR for the Benjamini-Hochberg selection
    Returns
    -------
    feats_df : pandas.DataFrame
    """
    import pandas as pd
    from tsfresh import extract_features, select_features
    from tsfresh.utilities.dataframe_functions import impute

    n_samples, n_timesteps = X_norm.shape
    ids = np.repeat(np.arange(n_samples), n_timesteps)
    time_vec = np.tile(np.arange(n_timesteps), n_samples)
    vals = X_norm.flatten()
    df_long = pd.DataFrame({"id": ids, "time": time_vec, "value": vals})

    extracted = extract_features(
        df_long, column_id="id", column_sort="time",
        column_value="value", n_jobs=n_jobs, disable_progressbar=True
    )
    impute(extracted)

    if y is None:
        return extracted

    y_s = pd.Series(y, index=extracted.index)
    selected = select_features(extracted, y_s, fdr_level=fdr_level)
    # Two-step fallback so the pipeline never crashes on edge cases.
    if selected.shape[1] == 0:
        selected = select_features(extracted, y_s, fdr_level=0.20)
    if selected.shape[1] == 0:
        selected = extracted.copy()
    return selected
