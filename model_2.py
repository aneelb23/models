"""
Multi-channel Marketing Mix Model using Google's LightweightMMM.
Uses Adstock + Hill saturation (hill_adstock), Calendar effects as extra_features.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import date
import os

try:
    from lightweight_mmm import lightweight_mmm
    HAS_LIGHTWEIGHT_MMM = True
except ImportError:
    HAS_LIGHTWEIGHT_MMM = False

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(SCRIPT_DIR, "your_marketing_data.csv")
TARGET_COL = "Reservations"
DATE_COL = "Date"
OUTPUT_PREFIX = os.path.join(SCRIPT_DIR, "model_2")
CHART_PATH = os.path.join(SCRIPT_DIR, "channel_contribution_chart.png")
CALENDAR_EFFECTS = ["weekend", "holiday", "day_of_week"]

# LightweightMMM fit settings (Bayesian sampling)
N_WARMUP = 500
N_SAMPLES = 500


def _is_holiday(d):
    """Return True if date d is a US/relevant holiday (restaurant-focused)."""
    m, day = d.month, d.day
    if (m, day) in [(1, 1), (2, 14), (7, 4), (12, 25), (12, 31)]:
        return True
    if m == 11:
        wd = date(d.year, 11, 1).weekday()
        thanksgiving_day = 22 + (3 - wd) % 7
        if day == thanksgiving_day:
            return True
    easter_years = {2024: (3, 31), 2025: (4, 20), 2026: (4, 5)}
    if d.year in easter_years and (m, day) == easter_years[d.year]:
        return True
    if m == 5 and d.weekday() == 6 and 8 <= day <= 14:
        return True
    if m == 6 and d.weekday() == 6 and 15 <= day <= 21:
        return True
    return False


def build_calendar_features(dates, effects=None):
    """Build calendar effect features from date series."""
    effects = effects or ["weekend", "holiday"]
    dates = pd.to_datetime(dates)
    out = {}
    if "weekend" in effects:
        out["weekend"] = (dates.dt.dayofweek >= 5).astype(float)
    if "holiday" in effects:
        out["holiday"] = dates.dt.date.apply(_is_holiday).astype(float)
    if "day_of_week" in effects:
        for dow in range(1, 7):
            out[f"dow_{dow}"] = (dates.dt.dayofweek == dow).astype(float)
    return pd.DataFrame(out)


def load_and_prepare_data():
    """Load CSV, pivot Date+Channel+Spend to wide format, aggregate Reservations by date."""
    if not os.path.isfile(DATA_FILE):
        print(f"File {DATA_FILE} not found. Creating dummy data...")
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=180, freq="D")
        df = pd.DataFrame({
            "Date": dates.repeat(2),
            "Channel": ["Search", "Social"] * 180,
            "Spend": np.random.uniform(100, 1000, 360),
            "Reservations": np.random.uniform(5, 50, 360),
        })
    else:
        df = pd.read_csv(DATA_FILE)
        df.columns = df.columns.str.strip()
        if "Date" not in df.columns:
            df = pd.read_csv(DATA_FILE, skiprows=14)
            df.columns = df.columns.str.strip()

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    spend_pivot = df.pivot_table(
        index=DATE_COL, columns="Channel", values="Spend", aggfunc="sum"
    ).fillna(0)
    reservations = df.groupby(DATE_COL)[TARGET_COL].sum()
    df_wide = spend_pivot.join(reservations).reset_index()
    df_wide = df_wide.sort_values(DATE_COL).reset_index(drop=True)
    cal_df = build_calendar_features(df_wide[DATE_COL], CALENDAR_EFFECTS)
    df_wide = pd.concat([df_wide.reset_index(drop=True), cal_df], axis=1)
    return df_wide


def _run_custom_mmm():
    """Fallback: custom scipy-based MMM when lightweight_mmm is not installed."""
    import warnings
    from scipy.optimize import minimize

    def apply_adstock(x, theta):
        x = np.array(x, dtype=float)
        adstocked = np.zeros_like(x)
        for t in range(len(x)):
            adstocked[t] = x[t] if t == 0 else x[t] + theta * adstocked[t - 1]
        return adstocked

    def apply_hill(x, alpha, gamma):
        x = np.maximum(x, 1e-10)
        return (x**alpha) / (x**alpha + gamma**alpha)

    def predict(params, X, C):
        intercept = params[0]
        y = np.full(X.shape[0], intercept)
        for i in range(X.shape[1]):
            idx = 1 + i * 4
            b, th, a, g = params[idx : idx + 4]
            y += b * apply_hill(apply_adstock(X.iloc[:, i].values, th), a, g)
        if C is not None and C.size > 0:
            cal_start = 1 + X.shape[1] * 4
            y += np.dot(C, params[cal_start : cal_start + C.shape[1]])
        return y

    def obj(p, X, y, C):
        return np.sqrt(np.mean((y - predict(p, X, C)) ** 2))

    df = load_and_prepare_data()
    channel_cols = [c for c in df.columns if c not in [TARGET_COL, DATE_COL] and not c.startswith("dow_") and c not in ("weekend", "holiday")]
    cal_cols = [c for c in df.columns if c in ("weekend", "holiday") or c.startswith("dow_")]
    if not channel_cols:
        raise ValueError("No channel spend columns found.")
    X = df[channel_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).values
    C = df[cal_cols].values.astype(float) if cal_cols else None

    init = [max(y.min(), 1)]
    bounds = [(0, None)]
    for col in channel_cols:
        med = max(X[col].median(), 1)
        init.extend([y.mean() / len(channel_cols), 0.3, 1.0, med])
        gamma_max = max(X[col].max() * 2, med * 2, 1)
        bounds.extend([(0, None), (0, 0.9), (0.1, 3.0), (0.1, gamma_max)])
    for _ in cal_cols:
        init.append(0)
        bounds.append((None, None))

    warnings.warn("lightweight_mmm not installed. Using custom scipy-based MMM.")
    res = minimize(obj, init, args=(X, y, C), bounds=bounds, method="L-BFGS-B")
    return df, channel_cols, cal_cols, X, y, C, res.x, predict(res.x, X, C), None


def run_mmm():
    if not HAS_LIGHTWEIGHT_MMM:
        _run_and_output_custom(_run_custom_mmm())
        return

    df = load_and_prepare_data()
    channel_cols = [c for c in df.columns if c not in [TARGET_COL, DATE_COL] and not c.startswith("dow_") and c not in ("weekend", "holiday")]
    cal_cols = [c for c in df.columns if c in ("weekend", "holiday") or c.startswith("dow_")]
    if not channel_cols:
        raise ValueError("No channel spend columns found.")

    media_data = df[channel_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    target = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).values
    extra_features = df[cal_cols].values.astype(float) if cal_cols else None

    print(f"Fitting LightweightMMM (hill_adstock) for {len(channel_cols)} channels: {channel_cols}")
    if cal_cols:
        print(f"Extra features (calendar): {cal_cols}")
    print(f"Running Bayesian inference (warmup={N_WARMUP}, samples={N_SAMPLES})...")

    mmm = lightweight_mmm.LightweightMMM(model_name="hill_adstock")
    mmm.fit(
        media_data=media_data,
        target=target,
        extra_features=extra_features,
        number_warmup=N_WARMUP,
        number_samples=N_SAMPLES,
    )

    y_pred = mmm.predict(media_data=media_data, extra_features=extra_features)
    y_pred_mean = np.mean(y_pred, axis=0)

    try:
        channel_contrib = mmm.compute_channel_contribution_original_scale(
            media_data=media_data,
            extra_features=extra_features,
        )
        contrib_mean = np.mean(channel_contrib, axis=0)
    except Exception:
        contrib_mean = None

    _run_and_output_lmmm(
        df, channel_cols, cal_cols, media_data, target, extra_features,
        mmm, y_pred_mean, contrib_mean,
    )


def _run_and_output_lmmm(df, channel_cols, cal_cols, media_data, target, extra_features,
                         mmm, y_pred_mean, contrib_mean):
    """Generate outputs using LightweightMMM results."""
    n_media = len(channel_cols)
    n_extra = extra_features.shape[1] if extra_features is not None else 0

    if contrib_mean is not None and contrib_mean.ndim >= 2:
        if contrib_mean.ndim == 3:
            contrib_mean = np.mean(contrib_mean, axis=0)
        n_periods, n_comp = contrib_mean.shape
        idx = 0
        baseline_contrib = contrib_mean[:, idx] if n_comp > idx else np.full(n_periods, target.mean() * 0.5)
        idx += 1
        media_contribs = contrib_mean[:, idx : idx + n_media] if n_comp >= idx + n_media else np.zeros((n_periods, n_media))
        idx += n_media
        extra_contribs = contrib_mean[:, idx : idx + n_extra] if n_extra > 0 and n_comp >= idx + n_extra else None
    else:
        baseline_contrib = np.full(len(df), target.mean() * 0.5)
        media_contribs = np.zeros((len(df), n_media))
        extra_contribs = None

    n_obs = len(df)
    if len(baseline_contrib) != n_obs:
        baseline_contrib = np.broadcast_to(baseline_contrib[:1], n_obs) if len(baseline_contrib) >= 1 else np.full(n_obs, target.mean() * 0.5)
    if media_contribs is not None and media_contribs.shape[0] != n_obs:
        media_contribs = np.tile(media_contribs.mean(axis=0), (n_obs, 1)) if media_contribs.size > 0 else np.zeros((n_obs, n_media))
    if media_contribs is None:
        media_contribs = np.zeros((n_obs, n_media))

    contributions = pd.DataFrame(index=df.index)
    contributions["Baseline (Organic)"] = baseline_contrib[:n_obs]
    for i, col in enumerate(channel_cols):
        contributions[col] = media_contribs[:n_obs, i]
    dow_labels = {"dow_1": "Tue", "dow_2": "Wed", "dow_3": "Thu", "dow_4": "Fri", "dow_5": "Sat", "dow_6": "Sun"}
    if extra_contribs is not None and cal_cols and extra_contribs.shape[0] >= n_obs:
        for j, cal_name in enumerate(cal_cols):
            if j < extra_contribs.shape[1]:
                label = dow_labels.get(cal_name, cal_name)
                contributions[f"Calendar: {label}"] = extra_contribs[:n_obs, j]

    summary = contributions.sum().to_frame("Total Reservations")
    total = summary["Total Reservations"].sum()
    summary["Share %"] = (summary["Total Reservations"] / total) * 100 if total else 0

    print("\n" + "=" * 50)
    print("MMM CONTRIBUTION SUMMARY (LightweightMMM)")
    print("=" * 50)
    print(summary.round(2))

    summary.to_csv(f"{OUTPUT_PREFIX}_contribution_summary.csv")
    contrib_full = pd.concat([df[[DATE_COL, TARGET_COL]], contributions], axis=1)
    contrib_full["Predicted"] = y_pred_mean
    contrib_full.to_csv(f"{OUTPUT_PREFIX}_contributions_full.csv", index=False)

    try:
        from lightweight_mmm import preprocessing
        media_scaler = preprocessing.CustomScaler()
        target_scaler = preprocessing.CustomScaler()
        media_scaler.fit(media_data)
        target_scaler.fit(target.reshape(-1, 1))
        fig, _ = mmm.plot_response_curves(media_scaler=media_scaler, target_scaler=target_scaler)
        if fig is not None:
            fig.savefig(f"{OUTPUT_PREFIX}_response_curves_lmmm.png", dpi=150)
            plt.close(fig)
            print(f"Saved: {OUTPUT_PREFIX}_response_curves_lmmm.png")
    except Exception as e:
        print(f"Response curves (LightweightMMM): {e}")

    rc_df = _build_response_curves_from_trace(mmm, channel_cols, media_data)
    if rc_df is not None:
        rc_df.to_csv(f"{OUTPUT_PREFIX}_response_curves.csv", index=False)
        _plot_response_curves(rc_df, channel_cols, media_data, contributions)

    channel_only_cols = ["Baseline (Organic)"] + list(channel_cols)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(df[DATE_COL], [contributions[c].values for c in channel_only_cols], labels=channel_only_cols, alpha=0.8)
    ax.plot(df[DATE_COL], target, color="black", label="Actual Reservations", linewidth=1)
    ax.set_title("Daily Channel Contribution (LightweightMMM)")
    ax.set_ylabel("Reservations")
    ax.legend(loc="upper left")
    ax.set_xlim(df[DATE_COL].min(), df[DATE_COL].max())
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()
    print(f"Saved: {CHART_PATH}")

    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4.plot(df[DATE_COL], target, color="black", label="Actual Reservations", linewidth=1)
    ax4.plot(df[DATE_COL], y_pred_mean, color="crimson", alpha=0.8, linestyle="--", label="Predicted")
    ax4.set_title("Actual vs Predicted Reservations (LightweightMMM)")
    ax4.set_xlabel("Date")
    ax4.set_ylabel("Reservations")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_actual_vs_predicted.png", dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_PREFIX}_actual_vs_predicted.png")


def _build_response_curves_from_trace(mmm, channel_cols, media_data):
    """Build response curves. LightweightMMM does not expose raw curves; use placeholder for CSV."""
    n_points = 100
    curves = []
    for i, col in enumerate(channel_cols):
        spend_max = max(media_data[:, i].max() * 1.5, 100)
        spend_range = np.linspace(0, spend_max, n_points)
        for s in spend_range:
            curves.append({"Channel": col, "Spend": float(s), "Reservations": np.nan})
    return pd.DataFrame(curves)


def _plot_response_curves(rc_df, channel_cols, media_data, contributions):
    """Plot response curves (custom charts when LightweightMMM native plot not used)."""
    valid = rc_df["Reservations"].notna().any()
    if not valid:
        return
    n_ch = len(channel_cols)
    n_cols = 3
    n_rows = (n_ch + n_cols - 1) // n_cols
    fig2, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = np.atleast_2d(axes)
    for i, col in enumerate(channel_cols):
        row, col_idx = i // n_cols, i % n_cols
        ax = axes[row, col_idx]
        ch_data = rc_df[rc_df["Channel"] == col].dropna(subset=["Reservations"])
        if not ch_data.empty:
            ax.plot(ch_data["Spend"], ch_data["Reservations"], color="steelblue", lw=2)
        ax.scatter(media_data[:, i], contributions[col].values, alpha=0.3, s=10, color="crimson")
        ax.set_title(f"{col} Response Curve")
        ax.set_xlabel("Spend ($)")
        ax.set_ylabel("Reservations")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    for j in range(i + 1, n_rows * n_cols):
        axes[j // n_cols, j % n_cols].axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_response_curves_chart.png", dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_PREFIX}_response_curves_chart.png")

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(channel_cols)))
    for i, col in enumerate(channel_cols):
        ch_data = rc_df[rc_df["Channel"] == col].dropna(subset=["Reservations"])
        if not ch_data.empty:
            ax3.plot(ch_data["Spend"], ch_data["Reservations"], lw=2, color=colors[i], label=col)
    ax3.set_title("Response Curves by Channel (LightweightMMM)")
    ax3.set_xlabel("Spend ($)")
    ax3.set_ylabel("Reservations")
    ax3.legend(loc="lower right")
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(left=0)
    ax3.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_response_curves_all.png", dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_PREFIX}_response_curves_all.png")


def _run_and_output_custom(result):
    """Output generation for custom (fallback) MMM."""
    df, channel_cols, cal_cols, X, y, C, params, y_pred, _ = result
    contributions = pd.DataFrame(index=df.index)
    contributions["Baseline (Organic)"] = params[0]

    def adstock(x, th):
        z = np.zeros_like(x)
        for t in range(len(x)):
            z[t] = x[t] if t == 0 else x[t] + th * z[t - 1]
        return z

    def hill(x, a, g):
        x = np.maximum(x, 1e-10)
        return (x**a) / (x**a + g**a)

    for i, col in enumerate(channel_cols):
        idx = 1 + i * 4
        b, th, a, g = params[idx : idx + 4]
        contributions[col] = b * hill(adstock(X[col].values, th), a, g)

    dow_labels = {"dow_1": "Tue", "dow_2": "Wed", "dow_3": "Thu", "dow_4": "Fri", "dow_5": "Sat", "dow_6": "Sun"}
    cal_start = 1 + len(channel_cols) * 4
    for j, cal_name in enumerate(cal_cols):
        contributions[f"Calendar: {dow_labels.get(cal_name, cal_name)}"] = C[:, j] * params[cal_start + j]

    summary = contributions.sum().to_frame("Total Reservations")
    total = summary["Total Reservations"].sum()
    summary["Share %"] = (summary["Total Reservations"] / total) * 100 if total else 0
    print("\n" + "=" * 50)
    print("MMM CONTRIBUTION SUMMARY (Custom Fallback)")
    print("=" * 50)
    print(summary.round(2))

    summary.to_csv(f"{OUTPUT_PREFIX}_contribution_summary.csv")
    contrib_full = pd.concat([df[[DATE_COL, TARGET_COL]], contributions], axis=1)
    contrib_full["Predicted"] = y_pred
    contrib_full.to_csv(f"{OUTPUT_PREFIX}_contributions_full.csv", index=False)

    rc_df = []
    for i, col in enumerate(channel_cols):
        idx = 1 + i * 4
        b, th, a, g = params[idx : idx + 4]
        smax = max(X[col].max() * 1.5, 100)
        sr = np.linspace(0, smax, 100)
        resp = b * hill(np.maximum(sr, 1e-10), a, g)
        for s, r in zip(sr, resp):
            rc_df.append({"Channel": col, "Spend": s, "Reservations": r})
    rc_df = pd.DataFrame(rc_df)
    rc_df.to_csv(f"{OUTPUT_PREFIX}_response_curves.csv", index=False)

    channel_only_cols = ["Baseline (Organic)"] + list(channel_cols)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(df[DATE_COL], [contributions[c].values for c in channel_only_cols], labels=channel_only_cols, alpha=0.8)
    ax.plot(df[DATE_COL], y, color="black", label="Actual Reservations", linewidth=1)
    ax.set_title("Daily Channel Contribution (Custom Fallback)")
    ax.set_ylabel("Reservations")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()

    _plot_response_curves(rc_df, channel_cols, X.values, contributions)

    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4.plot(df[DATE_COL], y, color="black", label="Actual Reservations", linewidth=1)
    ax4.plot(df[DATE_COL], y_pred, color="crimson", alpha=0.8, linestyle="--", label="Predicted")
    ax4.set_title("Actual vs Predicted Reservations")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Budget optimization (custom MMM only; uses fitted params directly)
    try:
        from budget_optimization import run_budget_optimization
        run_budget_optimization(
            params, channel_cols, df,
            output_prefix=f"{OUTPUT_PREFIX}_budget_optimization"
        )
    except ImportError:
        pass
    except Exception as e:
        print(f"Budget optimization skipped: {e}")

    print(f"\nSaved: {OUTPUT_PREFIX}_*.csv, {CHART_PATH}")


def _fit_custom_mmm_silent():
    """Fit custom MMM without generating outputs. Returns (params, channel_cols, df) or None."""
    from scipy.optimize import minimize

    def apply_adstock(x, theta):
        x = np.array(x, dtype=float)
        z = np.zeros_like(x)
        for t in range(len(x)):
            z[t] = x[t] if t == 0 else x[t] + theta * z[t - 1]
        return z

    def apply_hill(x, alpha, gamma):
        x = np.maximum(x, 1e-10)
        return (x**alpha) / (x**alpha + gamma**alpha)

    def predict(params, X, C):
        intercept = params[0]
        y = np.full(X.shape[0], intercept)
        for i in range(X.shape[1]):
            idx = 1 + i * 4
            b, th, a, g = params[idx : idx + 4]
            y += b * apply_hill(apply_adstock(X.iloc[:, i].values, th), a, g)
        if C is not None and C.size > 0:
            cal_start = 1 + X.shape[1] * 4
            y += np.dot(C, params[cal_start : cal_start + C.shape[1]])
        return y

    def obj(p, X, y, C):
        return np.sqrt(np.mean((y - predict(p, X, C)) ** 2))

    df = load_and_prepare_data()
    channel_cols = [c for c in df.columns if c not in [TARGET_COL, DATE_COL] and not c.startswith("dow_") and c not in ("weekend", "holiday")]
    cal_cols = [c for c in df.columns if c in ("weekend", "holiday") or c.startswith("dow_")]
    if not channel_cols:
        return None
    X = df[channel_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).values
    C = df[cal_cols].values.astype(float) if cal_cols else None

    init = [max(y.min(), 1)]
    bounds = [(0, None)]
    for col in channel_cols:
        med = max(X[col].median(), 1)
        init.extend([y.mean() / len(channel_cols), 0.3, 1.0, med])
        gamma_max = max(X[col].max() * 2, med * 2, 1)
        bounds.extend([(0, None), (0, 0.9), (0.1, 3.0), (0.1, gamma_max)])
    for _ in cal_cols:
        init.append(0)
        bounds.append((None, None))

    res = minimize(obj, init, args=(X, y, C), bounds=bounds, method="L-BFGS-B")
    return res.x, channel_cols, df


def fit_mmm_return_params():
    """
    Fit the MMM and return (params, channel_cols, df) for use by budget_optimization.
    Uses custom scipy-based MMM (LightweightMMM not supported for budget opt yet).
    Returns None if fitting fails or LightweightMMM is in use.
    """
    if HAS_LIGHTWEIGHT_MMM:
        return None
    try:
        params, channel_cols, df = _fit_custom_mmm_silent()
        return params, channel_cols, df
    except Exception:
        return None


if __name__ == "__main__":
    run_mmm()
