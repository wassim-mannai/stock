"""Complete ARDL/NARDL pipeline with diagnostics and volatility modeling.

This script implements the BTC/EWT pipeline described in the article draft, with
improved validation, configurability, and diagnostics.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats
from scipy.stats import f as f_dist
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch,
    het_white,
    recursive_olsresiduals,
)
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.ardl import ARDL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    file_path: Path
    output_path: Optional[Path]
    date_col: str
    price_cols: Tuple[str, ...]
    p_max: int
    q_max: int
    arima_p_max: int
    arima_q_max: int
    use_nardl: bool
    threshold_type: str
    nardl_force_same_q: bool
    robust_cov: str
    hac_maxlags: int
    lb_lags: Tuple[int, ...]
    cusum_alpha: float
    cusumsq_boot: int


DEFAULT_CONFIG = PipelineConfig(
    file_path=Path("D:/Projects/Thése 2026/Base Time Series 2026 (Article)_CLEANED_WITH_WEEKENDS_AND_HOLIDAYS.xlsx"),
    output_path=None,
    date_col="Date",
    price_cols=("BTC_price", "EWT_price", "BRENT_price", "CLEAN_index", "CYBER_index"),
    p_max=5,
    q_max=6,
    arima_p_max=10,
    arima_q_max=10,
    use_nardl=True,
    threshold_type="zero",
    nardl_force_same_q=True,
    robust_cov="HAC",
    hac_maxlags=12,
    lb_lags=(10, 20, 40),
    cusum_alpha=0.95,
    cusumsq_boot=1000,
)


# =============================================================================
# UTILS
# =============================================================================

def print_section(title: str, char: str = "=") -> None:
    width = 100
    banner = char * width
    LOGGER.info("\n%s\n %s\n%s", banner, title, banner)


def clean_column_name(value: str) -> str:
    value = str(value).strip()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^\w_]", "", value)
    return value


def robust_numeric_conversion(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(",", ".", regex=False)
    cleaned = cleaned.str.replace(r"[^0-9eE\.\-\+]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, ".": np.nan, "-": np.nan, "+": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def safe_log_transform(series: pd.Series) -> pd.Series:
    series = series.astype(float)
    series = series.where(series > 0, np.nan)
    return np.log(series)


def robustify_result(res, config: PipelineConfig):
    try:
        if config.robust_cov.upper() == "HAC":
            return res.get_robustcov_results(cov_type="HAC", maxlags=config.hac_maxlags)
        return res.get_robustcov_results(cov_type="HC1")
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Failed to robustify covariance: %s", exc)
        return res


def validate_cusum_alpha(alpha: float) -> float:
    allowed = np.array([0.90, 0.95, 0.99])
    value = float(alpha)
    if value in allowed:
        return value
    return float(allowed[np.argmin(np.abs(allowed - value))])


def align_yX(y: pd.Series, X: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    idx = y.index.intersection(X.index)
    y2 = y.loc[idx].astype(float)
    X2 = X.loc[idx].astype(float)
    z = pd.concat([y2, X2], axis=1).dropna()
    y3 = z.iloc[:, 0]
    X3 = z.iloc[:, 1:]
    if "const" not in X3.columns:
        X3 = sm.add_constant(X3, has_constant="add")
    return y3, X3


def arima_sigma2(fit) -> float:
    if hasattr(fit, "scale") and fit.scale is not None:
        try:
            scale = float(fit.scale)
            if np.isfinite(scale) and scale > 0:
                return scale
        except Exception:
            pass
    try:
        fr = getattr(fit, "filter_results", None)
        if fr is not None and hasattr(fr, "scale"):
            scale = float(fr.scale)
            if np.isfinite(scale) and scale > 0:
                return scale
    except Exception:
        pass
    try:
        residuals = np.asarray(fit.resid, dtype=float)
        scale = float(np.nanvar(residuals, ddof=1))
        if np.isfinite(scale) and scale > 0:
            return scale
    except Exception:
        pass
    return 1.0


def ensure_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


# =============================================================================
# LOAD DATA
# =============================================================================

def load_and_clean_data(config: PipelineConfig) -> pd.DataFrame:
    print_section("DATA LOADING AND PREPROCESSING")
    df = pd.read_excel(config.file_path)

    original_cols = df.columns.tolist()
    df.columns = [clean_column_name(c) for c in df.columns]
    LOGGER.info("Loaded %s rows, %s columns", len(df), len(df.columns))
    LOGGER.info("Columns mapping: %s", dict(zip(df.columns, original_cols)))

    date_col = clean_column_name(config.date_col)
    ensure_required_columns(df, [date_col])

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)
    LOGGER.info("Date range: %s to %s", df.index.min(), df.index.max())

    log_cols = []
    for col in config.price_cols:
        cleaned_col = clean_column_name(col)
        ensure_required_columns(df, [cleaned_col])

        df[cleaned_col] = robust_numeric_conversion(df[cleaned_col])
        non_pos = (df[cleaned_col] <= 0).sum()
        if non_pos > 0:
            LOGGER.warning("%s non-positive values in %s set to NaN", non_pos, col)
            df[cleaned_col] = df[cleaned_col].where(df[cleaned_col] > 0, np.nan)

        ln = f"ln_{cleaned_col}"
        df[ln] = safe_log_transform(df[cleaned_col])
        df[f"dln_{cleaned_col}"] = df[ln].diff()
        log_cols.append(ln)

    df_clean = df.dropna(subset=log_cols).copy()
    LOGGER.info("Final dataset: %s observations", len(df_clean))
    return df_clean


# =============================================================================
# UNIT ROOT TESTS
# =============================================================================

def unit_root_tests(series: pd.Series, var_name: str) -> Dict[str, Dict[str, float]]:
    LOGGER.info("\n%s\nUnit Root Tests: %s\n%s", "=" * 60, var_name, "=" * 60)
    s = series.dropna()
    results: Dict[str, Dict[str, float]] = {"ADF": {}, "KPSS": {}}

    LOGGER.info("ADF:")
    for trend in ["n", "c", "ct"]:
        result = adfuller(s, regression=trend, autolag="AIC")
        label = {"n": "No trend", "c": "Constant", "ct": "Const+Trend"}[trend]
        LOGGER.info("  %s: stat=%.4f p=%.4f", label, result[0], result[1])
        results["ADF"][label] = float(result[1])

    LOGGER.info("KPSS:")
    for trend in ["c", "ct"]:
        label = {"c": "Constant", "ct": "Trend"}[trend]
        try:
            result = kpss(s, regression=trend, nlags="auto")
            LOGGER.info("  %s: stat=%.4f p=%.4f", label, result[0], result[1])
            results["KPSS"][label] = float(result[1])
        except Exception as exc:
            LOGGER.warning("  %s: error %s", label, exc)
    return results


# =============================================================================
# ARDL HELPERS
# =============================================================================

def extract_ardl_orders(params_index, y_name: str, x_list: List[str]):
    p = 0
    pat_y = re.compile(rf"{re.escape(y_name)}\.L(\d+)")
    for nm in params_index:
        match = pat_y.match(str(nm))
        if match:
            p = max(p, int(match.group(1)))

    q = {}
    for x in x_list:
        qx = 0
        found = False
        pat_x = re.compile(rf"{re.escape(x)}\.L(\d+)")
        for nm in params_index:
            match = pat_x.match(str(nm))
            if match:
                found = True
                qx = max(qx, int(match.group(1)))
        q[x] = qx if found else 0
    return p, q


def check_variable_in_model(res, var_name: str) -> bool:
    if res is None:
        return False
    names = list(res.params.index)
    return any(str(n).startswith(f"{var_name}.L") for n in names)


def fit_ardl_gridsearch_3exog(
    df: pd.DataFrame,
    y: str,
    x_brent: str,
    x_clean: str,
    x_cyber: str,
    max_p: int,
    max_q: int,
    trend: str,
    config: PipelineConfig,
):
    """Robust ARDL via AIC grid-search for 3 exog.

    [BRENT, CLEAN] = independents (force q>=1 for both)
    [CYBER] = control (q can be 0)
    """
    x_list = [x_brent, x_clean, x_cyber]
    best_res, best_aic, best_orders = None, np.inf, None

    for p in range(1, max_p + 1):
        for q_b in range(1, max_q + 1):
            for q_cl in range(1, max_q + 1):
                for q_cy in range(0, max_q + 1):
                    orders = [q_b, q_cl, q_cy]
                    try:
                        model = ARDL(df[y], lags=p, exog=df[x_list], order=orders, trend=trend)
                        res = robustify_result(model.fit(), config)

                        if not check_variable_in_model(res, x_brent):
                            continue
                        if not check_variable_in_model(res, x_clean):
                            continue

                        if res.aic < best_aic:
                            best_aic = float(res.aic)
                            p_true, q_true = extract_ardl_orders(res.params.index, y, x_list)
                            best_res = res
                            best_orders = {"p": p_true, "q": q_true}
                    except Exception:
                        continue

    return best_res, best_orders, x_list


def build_ardl_design(df, y, x_list, p, q_dict, index_like):
    X = pd.DataFrame(index=index_like)
    for x in x_list:
        qx = q_dict.get(x, 0)
        for lag in range(qx + 1):
            X[f"{x}.L{lag}"] = df[x].shift(lag).loc[index_like]
    for lag in range(1, p + 1):
        X[f"{y}.L{lag}"] = df[y].shift(lag).loc[index_like]
    return X


# =============================================================================
# NARDL (BRENT POS/NEG same q)
# =============================================================================

def create_nardl_variables(df: pd.DataFrame, x_main: str, threshold_type: str):
    df = df.copy()
    dx = df[x_main].diff()
    if threshold_type == "zero":
        pos = dx.where(dx > 0, 0)
        neg = (-dx).where(dx < 0, 0)
    elif threshold_type == "mean":
        mean_dx = dx.mean()
        pos = dx.where(dx > mean_dx, 0)
        neg = (-dx).where(dx < mean_dx, 0)
    else:
        raise ValueError("threshold_type must be 'zero' or 'mean'")

    x_pos = f"{x_main}_POS"
    x_neg = f"{x_main}_NEG"
    df[x_pos] = pos.cumsum()
    df[x_neg] = neg.cumsum()
    return df, x_pos, x_neg


def fit_nardl_brent_same_q(
    dfN: pd.DataFrame,
    y: str,
    brent_pos: str,
    brent_neg: str,
    x_clean: str,
    x_cyber: str,
    max_p: int,
    max_q: int,
    trend: str,
    config: PipelineConfig,
):
    """NARDL exog = [BRENT_POS, BRENT_NEG, CLEAN, CYBER].

    Enforce SAME q for BRENT_POS and BRENT_NEG -> q, allow q_clean, q_cyber free.
    """
    exog_vars = [brent_pos, brent_neg, x_clean, x_cyber]
    best_res, best_aic, best_orders = None, np.inf, None

    for p in range(1, max_p + 1):
        for q in range(1, max_q + 1):
            for q_cl in range(1, max_q + 1):
                for q_cy in range(0, max_q + 1):
                    orders = [q, q, q_cl, q_cy]
                    try:
                        model = ARDL(dfN[y], lags=p, exog=dfN[exog_vars], order=orders, trend=trend)
                        res = robustify_result(model.fit(), config)
                        if res.aic < best_aic:
                            best_aic = float(res.aic)
                            p_true, q_true = extract_ardl_orders(res.params.index, y, exog_vars)
                            best_res = res
                            best_orders = {"p": p_true, "q": q_true, "q_same": q}
                    except Exception:
                        continue

    return best_res, best_orders, exog_vars


def calculate_nardl_long_run(
    params,
    y_name: str,
    x_pos: str,
    x_neg: str,
    x_clean: str,
    x_cyber: str,
    p: int,
    q_dict: dict,
):
    ar = [params.get(f"{y_name}.L{i}", 0) for i in range(1, p + 1)]
    denom = 1.0 - sum(ar)
    if denom == 0:
        denom = np.nan

    def lr(var):
        qv = q_dict.get(var, 0)
        coefs = [params.get(f"{var}.L{j}", 0) for j in range(qv + 1)]
        return sum(coefs) / denom

    theta_pos = lr(x_pos)
    theta_neg = lr(x_neg)
    return {
        "theta_pos": theta_pos,
        "theta_neg": theta_neg,
        "asymmetry": theta_pos - theta_neg,
        "phi": sum(ar) - 1,
        "theta_clean": lr(x_clean),
        "theta_cyber": lr(x_cyber),
    }


def wald_test_asymmetry(res, x_pos: str, x_neg: str, q_dict: dict):
    try:
        params = res.params
        cov = res.cov_params()
        R = np.zeros(len(params))

        for j in range(q_dict.get(x_pos, 0) + 1):
            name = f"{x_pos}.L{j}"
            if name in params.index:
                R[params.index.get_loc(name)] = 1
        for j in range(q_dict.get(x_neg, 0) + 1):
            name = f"{x_neg}.L{j}"
            if name in params.index:
                R[params.index.get_loc(name)] = -1

        Rb = R @ params.values
        RVR = R @ cov.values @ R
        if RVR <= 0:
            return None, None, "Singular covariance"
        w = (Rb**2) / RVR
        pval = 1 - f_dist.cdf(w, 1, res.df_resid)
        return float(w), float(pval), "OK"
    except Exception as exc:
        return None, None, str(exc)


# =============================================================================
# DIAGNOSTICS
# =============================================================================

def comprehensive_diagnostics(
    residuals: pd.Series, model_name: str, config: PipelineConfig, X_exog: Optional[pd.DataFrame] = None
):
    print_section(f"RESIDUAL DIAGNOSTICS — {model_name}")
    r = residuals.dropna().astype(float)
    n = len(r)
    if n < 30:
        LOGGER.warning("Too few observations: %s", n)
        return None

    jb_stat, jb_p = stats.jarque_bera(r)
    dw = durbin_watson(r)
    lb = acorr_ljungbox(r, lags=config.lb_lags, return_df=True)
    lb2 = acorr_ljungbox(r**2, lags=config.lb_lags, return_df=True)
    arch_stat, arch_p, _, _ = het_arch(r, nlags=10)

    LOGGER.info(
        "n=%s | mean=%.6f | std=%.6f | skew=%.3f | kurt=%.3f",
        n,
        r.mean(),
        r.std(),
        r.skew(),
        r.kurtosis() + 3,
    )
    LOGGER.info("Jarque-Bera: %.3f (p=%.4f) | Durbin-Watson: %.3f", jb_stat, jb_p, dw)
    LOGGER.info("LB p(resid): %s", {lag: float(lb.loc[lag, "lb_pvalue"]) for lag in config.lb_lags})
    LOGGER.info("LB p(resid^2): %s", {lag: float(lb2.loc[lag, "lb_pvalue"]) for lag in config.lb_lags})
    LOGGER.info("ARCH-LM(10): %.3f (p=%.4f)", arch_stat, arch_p)

    if X_exog is not None:
        try:
            y_al, X_al = align_yX(r, X_exog)
            if len(y_al) > X_al.shape[1] + 5:
                w_stat, w_p, _, _ = het_white(y_al, X_al)
                LOGGER.info("White: %.3f (p=%.4f)", w_stat, w_p)
        except Exception as exc:
            LOGGER.warning("White failed: %s", exc)

    fig = plt.figure(figsize=(16, 10))
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(r.index, r.values, linewidth=0.8)
    ax1.axhline(0, linestyle="--", alpha=0.5)
    ax1.set_title("Residuals")

    ax2 = plt.subplot(2, 3, 2)
    ax2.hist(r.values, bins=40, density=True, alpha=0.7, edgecolor="black")
    mu, sd = r.mean(), r.std()
    xs = np.linspace(r.min(), r.max(), 150)
    ax2.plot(xs, stats.norm.pdf(xs, mu, sd), linewidth=2)
    ax2.set_title("Histogram + Normal")

    ax3 = plt.subplot(2, 3, 3)
    stats.probplot(r.values, dist="norm", plot=ax3)
    ax3.set_title("Q-Q plot")

    ax4 = plt.subplot(2, 3, 4)
    plot_acf(r, ax=ax4, lags=40, alpha=0.05)
    ax4.set_title("ACF(resid)")

    ax5 = plt.subplot(2, 3, 5)
    plot_pacf(r, ax=ax5, lags=40, alpha=0.05, method="ywm")
    ax5.set_title("PACF(resid)")

    ax6 = plt.subplot(2, 3, 6)
    plot_acf(r**2, ax=ax6, lags=40, alpha=0.05)
    ax6.set_title("ACF(resid^2)")

    plt.suptitle(f"Diagnostics — {model_name}", y=1.02)
    plt.tight_layout()
    plt.show()

    return {"n": n, "jb_p": float(jb_p), "dw": float(dw), "arch_p": float(arch_p)}


# =============================================================================
# CUSUM / CUSUMSQ
# =============================================================================

def cusum_cusumsq_tests(
    residuals: pd.Series,
    X_exog: pd.DataFrame,
    model_name: str,
    config: PipelineConfig,
):
    print_section(f"CUSUM / CUSUMSQ — {model_name}")
    alpha = validate_cusum_alpha(config.cusum_alpha)

    y, X = align_yX(residuals, X_exog)
    if len(y) < 30:
        LOGGER.warning("Too few obs: %s", len(y))
        return None

    ols = sm.OLS(y, X).fit()

    rec = recursive_olsresiduals(ols, alpha=alpha)

    cusum = np.asarray(rec[-4], dtype=float).ravel()
    cusum_ci = np.asarray(rec[-3], dtype=float)
    cusumsq = np.asarray(rec[-2], dtype=float).ravel()

    T = len(cusum)
    idx = y.index[-T:]

    if cusum_ci.ndim == 2:
        if cusum_ci.shape[0] == 2 and cusum_ci.shape[1] == T:
            lo, hi = cusum_ci[0, :].ravel(), cusum_ci[1, :].ravel()
        elif cusum_ci.shape[0] == T and cusum_ci.shape[1] == 2:
            lo, hi = cusum_ci[:, 0].ravel(), cusum_ci[:, 1].ravel()
        else:
            flat = cusum_ci.ravel()
            lo, hi = np.full(T, flat[0]), np.full(T, flat[1] if flat.size > 1 else flat[0])
    else:
        flat = cusum_ci.ravel()
        lo, hi = np.full(T, flat[0]), np.full(T, flat[1] if flat.size > 1 else flat[0])

    fig, axes = plt.subplots(2, 1, figsize=(14, 6))

    ax = axes[0]
    ax.plot(idx, cusum, linewidth=1.6, label="CUSUM")
    ax.plot(idx, lo, "--", linewidth=1.2, label=f"Lower {int(alpha * 100)}%")
    ax.plot(idx, hi, "--", linewidth=1.2, label=f"Upper {int(alpha * 100)}%")
    ax.set_title(f"CUSUM — {model_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("CUSUM")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    stable_cusum = bool(np.all(cusum >= lo) and np.all(cusum <= hi))

    csq = np.asarray(cusumsq, dtype=float).ravel()
    T2 = len(csq)
    idx2 = y.index[-T2:]

    rng = np.random.default_rng(42)
    boot = np.zeros((config.cusumsq_boot, T2))
    for b in range(config.cusumsq_boot):
        e = rng.normal(size=T2)
        esq = e**2
        boot[b, :] = np.cumsum(esq) / np.sum(esq)

    lo2 = np.percentile(boot, 2.5, axis=0)
    hi2 = np.percentile(boot, 97.5, axis=0)

    ax = axes[1]
    ax.plot(idx2, csq, linewidth=1.6, label="CUSUMQ")
    ax.plot(idx2, lo2, "--", linewidth=1.2, label=f"Lower {int(alpha * 100)}% (boot)")
    ax.plot(idx2, hi2, "--", linewidth=1.2, label=f"Upper {int(alpha * 100)}% (boot)")
    ax.set_title(f"CUSUMQ — {model_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("CUSUMQ")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    stable_cusumsq = bool(np.all(csq >= lo2) and np.all(csq <= hi2))

    plt.tight_layout()
    plt.show()

    LOGGER.info(
        "CUSUM: %s | CUSUMQ: %s",
        "STABLE" if stable_cusum else "UNSTABLE",
        "STABLE" if stable_cusumsq else "UNSTABLE",
    )
    return {"cusum_stable": stable_cusum, "cusumsq_stable": stable_cusumsq}


# =============================================================================
# ARIMA
# =============================================================================

def arima_model_selection(
    residuals: pd.Series,
    max_p: int,
    max_q: int,
    model_name: str,
):
    print_section(f"ARIMA SELECTION — {model_name}")
    r = residuals.dropna().astype(float)
    if len(r) < 50:
        LOGGER.warning("Too few obs for ARIMA.")
        return None, None, None

    rows = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(r, order=(p, 0, q), enforce_stationarity=False, enforce_invertibility=False)
                fit = model.fit()
                rows.append((p, q, float(fit.aic), float(fit.bic), fit))
            except Exception:
                continue

    if not rows:
        LOGGER.error("No ARIMA converged.")
        return None, None, None

    rows.sort(key=lambda x: x[2])
    p, q, aic, bic, best = rows[0]
    LOGGER.info("Best ARIMA(%s,0,%s) | AIC=%.3f BIC=%.3f", p, q, aic, bic)
    LOGGER.info("%s", best.summary())

    innov = pd.Series(best.resid, index=r.index, name=f"innov_{model_name}")

    sig2 = arima_sigma2(best)
    std = pd.Series(best.resid, index=r.index) / np.sqrt(sig2)
    std = std.dropna()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(std, linewidth=0.8)
    axes[0, 0].set_title("Std residuals")
    axes[0, 0].axhline(0, linestyle="--", alpha=0.5)

    axes[0, 1].hist(std, bins=30, density=True, alpha=0.7, edgecolor="black")
    axes[0, 1].set_title("Std resid histogram")

    plot_acf(std, ax=axes[1, 0], lags=40, alpha=0.05)
    axes[1, 0].set_title("ACF(std resid)")

    plot_acf(std**2, ax=axes[1, 1], lags=40, alpha=0.05)
    axes[1, 1].set_title("ACF(std resid^2)")

    plt.suptitle(f"ARIMA diagnostics — {model_name}")
    plt.tight_layout()
    plt.show()

    return best, (p, 0, q), innov


# =============================================================================
# GARCH
# =============================================================================

def advanced_garch_modeling(innovations: pd.Series, model_name: str = "GARCH"):
    print_section(f"GARCH MODELING — {model_name}")
    s = innovations.dropna().astype(float)
    if len(s) < 100:
        LOGGER.warning("Too few obs for GARCH.")
        return None, None

    specs = [
        ("GARCH(1,1)", "GARCH", 1, 0, 1),
        ("EGARCH(1,1)", "EGARCH", 1, 0, 1),
        ("GJR(1,1)", "GARCH", 1, 1, 1),
    ]
    dists = ["normal", "t", "skewt"]

    rows = []
    for nm, vol, p, o, q in specs:
        for dist in dists:
            try:
                am = arch_model(s, mean="Zero", vol=vol, p=p, o=o, q=q, dist=dist)
                fit = am.fit(disp="off", show_warning=False)
                rows.append({"model": f"{nm}-{dist}", "aic": float(fit.aic), "bic": float(fit.bic), "fit": fit})
            except Exception:
                continue

    if not rows:
        LOGGER.error("No GARCH converged.")
        return None, None

    comp = pd.DataFrame(rows).sort_values("aic")
    best = comp.iloc[0]
    fit = best["fit"]

    LOGGER.info("Top models by AIC:\n%s", comp[["model", "aic", "bic"]].head(10).to_string(index=False))
    LOGGER.info("BEST: %s", best["model"])
    LOGGER.info("%s", fit.summary())

    return fit, comp


# =============================================================================
# PIPELINE
# =============================================================================

def run_complete_pipeline(
    df: pd.DataFrame,
    target: str,
    x_brent: str,
    x_clean: str,
    x_cyber: str,
    model_label: str,
    config: PipelineConfig,
):
    print_section(f"COMPLETE PIPELINE — {model_label}", "=")

    print_section("STEP 1: ARDL (Linear)")
    ardl_res, ardl_orders, x_list = fit_ardl_gridsearch_3exog(
        df, target, x_brent, x_clean, x_cyber, config.p_max, config.q_max, trend="c", config=config
    )
    if ardl_res is None:
        LOGGER.error("ARDL failed.")
        return {"label": model_label}

    LOGGER.info("ARDL: p=%s | q=%s | AIC=%.3f", ardl_orders["p"], ardl_orders["q"], float(ardl_res.aic))
    LOGGER.info("%s", ardl_res.summary())

    resid_ardl = pd.Series(ardl_res.resid, index=df.index[-len(ardl_res.resid) :], name=f"resid_ARDL_{model_label}")
    X_ardl = build_ardl_design(df, target, x_list, ardl_orders["p"], ardl_orders["q"], resid_ardl.index)

    comprehensive_diagnostics(resid_ardl, f"ARDL {model_label}", config, X_ardl)
    cusum_ardl = cusum_cusumsq_tests(resid_ardl, X_ardl, f"ARDL {model_label}", config)

    results = {
        "label": model_label,
        "ardl": {"model": ardl_res, "orders": ardl_orders, "residuals": resid_ardl},
        "cusum_ardl": cusum_ardl,
    }

    if config.use_nardl:
        print_section("STEP 1b: NARDL (BRENT Asymmetry, same q POS/NEG)")
        try:
            dfN, br_pos, br_neg = create_nardl_variables(df, x_brent, config.threshold_type)
            nres, nord, exog_vars = fit_nardl_brent_same_q(
                dfN, target, br_pos, br_neg, x_clean, x_cyber, config.p_max, config.q_max, trend="c", config=config
            )
            if nres is None:
                raise ValueError("NARDL failed.")

            LOGGER.info(
                "NARDL: p=%s | q_same=%s | q=%s | AIC=%.3f",
                nord["p"],
                nord["q_same"],
                nord["q"],
                float(nres.aic),
            )
            LOGGER.info("%s", nres.summary())

            lr = calculate_nardl_long_run(nres.params, target, br_pos, br_neg, x_clean, x_cyber, nord["p"], nord["q"])
            w_stat, w_p, _ = wald_test_asymmetry(nres, br_pos, br_neg, nord["q"])

            print_section("NARDL LONG-RUN")
            LOGGER.info("theta+ (BRENT): %.6f", lr["theta_pos"])
            LOGGER.info("theta- (BRENT): %.6f", lr["theta_neg"])
            LOGGER.info("asym (pos-neg): %.6f", lr["asymmetry"])
            LOGGER.info("theta CLEAN:    %.6f", lr["theta_clean"])
            LOGGER.info("theta CYBER:    %.6f", lr["theta_cyber"])
            if w_p is not None:
                LOGGER.info("Wald(H0: theta+=theta-) stat=%.3f p=%.4f", w_stat, w_p)

            resid_n = pd.Series(nres.resid, index=dfN.index[-len(nres.resid) :], name=f"resid_NARDL_{model_label}")
            X_n = build_ardl_design(dfN, target, exog_vars, nord["p"], nord["q"], resid_n.index)

            comprehensive_diagnostics(resid_n, f"NARDL {model_label}", config, X_n)
            cusum_n = cusum_cusumsq_tests(resid_n, X_n, f"NARDL {model_label}", config)

            results["nardl"] = {"model": nres, "orders": nord, "wald_p": w_p, "long_run": lr}
            results["cusum_nardl"] = cusum_n

        except Exception as exc:
            LOGGER.warning("NARDL failed: %s", exc)

    print_section("STEP 4: ARIMA on ARDL residuals")
    ar_fit, ar_order, innov = arima_model_selection(resid_ardl, config.arima_p_max, config.arima_q_max, f"ARDL-{model_label}")
    if ar_fit is None:
        LOGGER.warning("ARIMA failed.")
        return results

    comprehensive_diagnostics(innov, f"ARIMA innovations {model_label}", config)
    results["arima"] = {"model": ar_fit, "order": ar_order, "innov": innov}

    print_section("STEP 5: GARCH on ARIMA innovations")
    gfit, gcomp = advanced_garch_modeling(innov, model_name=model_label)
    results["garch"] = {"model": gfit, "comparison": gcomp}

    return results


# =============================================================================
# MAIN
# =============================================================================

def build_summary_table(results: List[Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {"Model": r.get("label", "NA")}

        ardl = r.get("ardl")
        if isinstance(ardl, dict) and ardl.get("model") is not None:
            row["ARDL_p"] = ardl["orders"]["p"]
            row["ARDL_q"] = str(ardl["orders"]["q"])
            row["ARDL_AIC"] = float(ardl["model"].aic)

            c1 = r.get("cusum_ardl")
            row["ARDL_CUSUM"] = "Yes" if isinstance(c1, dict) and c1.get("cusum_stable") else "No"
            row["ARDL_CUSUMQ"] = "Yes" if isinstance(c1, dict) and c1.get("cusumsq_stable") else "No"
        else:
            row["ARDL_AIC"] = np.nan

        nardl = r.get("nardl")
        if isinstance(nardl, dict) and nardl.get("model") is not None:
            row["NARDL_q_same"] = nardl["orders"].get("q_same", np.nan)
            row["NARDL_AIC"] = float(nardl["model"].aic)
            row["Wald_p"] = float(nardl["wald_p"]) if nardl.get("wald_p") is not None else np.nan

            c2 = r.get("cusum_nardl")
            row["NARDL_CUSUM"] = "Yes" if isinstance(c2, dict) and c2.get("cusum_stable") else "No"
            row["NARDL_CUSUMQ"] = "Yes" if isinstance(c2, dict) and c2.get("cusumsq_stable") else "No"
        else:
            row["NARDL_AIC"] = np.nan

        arima = r.get("arima")
        row["ARIMA"] = str(arima.get("order")) if isinstance(arima, dict) and arima.get("order") is not None else "NA"

        row["Has_GARCH"] = "Yes" if isinstance(r.get("garch"), dict) and r["garch"].get("model") is not None else "No"
        rows.append(row)

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Complete ARDL/NARDL pipeline with diagnostics.")
    parser.add_argument("--file", type=Path, default=DEFAULT_CONFIG.file_path, help="Excel data file path")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV for summary")
    parser.add_argument("--log-level", default="INFO", help="Logging level (INFO, DEBUG, WARNING)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(message)s")

    config = dataclasses.replace(DEFAULT_CONFIG, file_path=args.file, output_path=args.output)

    print_section("SYSTEM START (BRENT + CLEAN | control CYBER)", "#")
    LOGGER.info("Timestamp: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    df = load_and_clean_data(config)

    try:
        unit_root_tests(df["ln_BTC_price"], "ln_BTC_price")
        unit_root_tests(df["ln_EWT_price"], "ln_EWT_price")
    except Exception as exc:
        LOGGER.warning("Unit root tests failed: %s", exc)

    x_brent = "ln_BRENT_price"
    x_clean = "ln_CLEAN_index"
    x_cyber = "ln_CYBER_index"

    all_results = []
    all_results.append(run_complete_pipeline(df, "ln_BTC_price", x_brent, x_clean, x_cyber, "BTC", config))
    all_results.append(run_complete_pipeline(df, "ln_EWT_price", x_brent, x_clean, x_cyber, "EWT", config))

    print_section("FINAL SUMMARY", "#")
    summary = build_summary_table(all_results)
    if not summary.empty:
        LOGGER.info("\n%s", summary.to_string(index=False))
        if config.output_path:
            summary.to_csv(config.output_path, index=False)
            LOGGER.info("Summary saved to %s", config.output_path)

    print_section("DONE", "#")


if __name__ == "__main__":
    main()
