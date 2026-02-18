"""
Marketing Mix Model (MMM) forecast script.
Loads data from a path, fits a power-law saturation model, and writes forecast output.

Run:  python main.py
Dependencies:  pip install -r requirements.txt
"""
import os
import sys

try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit
except ImportError as e:
    print("Missing dependency:", e, file=sys.stderr)
    print("Install with:  pip install -r requirements.txt", file=sys.stderr)
    sys.exit(1)

# --- CONFIG: CSV and outputs are in the same folder as this script ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "your_marketing_data.csv"  # CSV filename in same folder as this script
DATA_PATH = os.path.join(SCRIPT_DIR, DATA_FILE)
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "model_forecast_output.csv")
CHART_PATH = os.path.join(SCRIPT_DIR, "forecast_chart.png")


def load_data():
    """Load CSV from DATA_PATH; keep column names as in file (Date, Spend, Reservations, Video Views, etc.)."""
    if os.path.isfile(DATA_PATH):
        # Try with header on first row; if that fails, try skipping metadata rows (e.g. skiprows=14)
        df = pd.read_csv(DATA_PATH)
        df.columns = df.columns.str.strip()
        if "Spend" not in df.columns or "Reservations" not in df.columns:
            df = pd.read_csv(DATA_PATH, skiprows=14)
            df.columns = df.columns.str.strip()
        # Metrics to aggregate by Date (sum)
        metric_cols = ["Spend", "Reservations", "Video Views", "Clicks", "Impressions", "Video Completes"]
        present = [c for c in metric_cols if c in df.columns]
        for c in present:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        agg_dict = {c: "sum" for c in present}
        if "Date" in df.columns and agg_dict:
            df = df.groupby("Date", as_index=False).agg(agg_dict)
        if "Spend" not in df.columns or "Reservations" not in df.columns:
            raise ValueError("CSV must include columns: Date, Spend, and Reservations.")
        df = df.dropna(subset=["Spend", "Reservations"])
        if df.empty:
            raise ValueError("No rows left after dropping missing Spend/Reservations.")
    else:
        np.random.seed(42)
        n = 30
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        Spend = np.maximum(np.random.uniform(500, 8000, n).cumsum() / n, 100)
        Reservations = np.maximum(2.0 * np.power(Spend, 0.6) + np.random.normal(0, 3, n), 0)
        Video_Views = np.maximum(Reservations * 50 + np.random.normal(0, 100, n), 0)
        df = pd.DataFrame({
            "Date": dates, "Spend": Spend, "Reservations": Reservations,
            "Video Views": Video_Views, "Clicks": (Spend * 2 + np.random.randint(0, 500, n)),
            "Impressions": (Video_Views * 10 + np.random.randint(0, 1000, n)),
        })
        print(f"Note: No data file at {DATA_PATH!r}. Using sample data.\n")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def main():
    # 1. Load data (columns: Date, Spend, Reservations, Video Views, Clicks, Impressions, ...)
    df = load_data()

    # 2. Power Law: Reservations = alpha * (Spend ^ beta)
    def power_law(x, alpha, beta):
        return alpha * np.power(x, beta)

    # 3. Fit model: Spend -> Reservations
    x_data = df["Spend"].values
    y_data = df["Reservations"].values
    popt, pcov = curve_fit(power_law, x_data, y_data, p0=[1.0, 0.7])
    alpha, beta = popt

    # 4. Forecast function
    def forecast_reservations(budget):
        return alpha * np.power(budget, beta)

    # 5. Build forecast output
    df["Predicted Reservations"] = forecast_reservations(df["Spend"].values)

    residuals = y_data - df["Predicted Reservations"].values
    rmse = np.sqrt(np.mean(residuals**2))
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    budget_levels = np.linspace(0, float(x_data.max() * 1.5), 50)
    forecast_df = pd.DataFrame({
        "Spend": budget_levels,
        "Forecast Reservations": forecast_reservations(budget_levels),
    })
    forecast_df.to_csv(OUTPUT_PATH, index=False)

    # Full output: Date, Spend, Reservations, Video Views, Clicks, Impressions, Predicted Reservations
    out_cols = ["Date", "Spend", "Reservations", "Video Views", "Clicks", "Impressions", "Video Completes", "Predicted Reservations"]
    output_full = df[[c for c in out_cols if c in df.columns]].copy()
    output_full.to_csv(OUTPUT_PATH.replace(".csv", "_full.csv"), index=False)

    # 6. Print summary (metric names capitalized)
    print("\n" + "=" * 50)
    print("MODEL FORECAST - SUMMARY")
    print("=" * 50)
    print("\n--- Model equation ---")
    print(f"  Reservations = {alpha:.4f} * (Spend ^ {beta:.4f})")
    print("\n--- Parameters ---")
    print(f"  Alpha (efficiency):  {alpha:.4f}")
    print(f"  Beta (saturation):   {beta:.4f}")
    print(f"  -> Beta < 1: diminishing returns")
    print("\n--- Fit quality ---")
    print(f"  RMSE:      {rmse:.4f}")
    print(f"  R-squared: {r_squared:.4f}")
    print("\n--- Sample forecasts ---")
    for spend in [x_data.max() * 0.25, x_data.max() * 0.5, x_data.max(), x_data.max() * 1.5]:
        if spend > 0:
            print(f"  ${spend:,.0f} Spend -> {forecast_reservations(spend):.2f} Reservations")
    print("\n--- Outputs ---")
    print(f"  Forecast table:  {OUTPUT_PATH}")
    print(f"  Full results:    {OUTPUT_PATH.replace('.csv', '_full.csv')}")
    print(f"  Chart:           {CHART_PATH}")
    print("=" * 50 + "\n")

    # 7. Graph: Spend vs Reservations (model curve + actuals)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x_data, y_data, color="steelblue", s=60, alpha=0.8, label="Actual data", zorder=2)
    x_range = np.linspace(0, x_data.max() * 1.2, 200)
    ax.plot(x_range, power_law(x_range, *popt), color="crimson", lw=2.5, label="Model curve (fit)", zorder=1)
    ax.set_xlabel("Spend ($)", fontsize=11)
    ax.set_ylabel("Reservations", fontsize=11)
    ax.set_title("Spend vs. Reservations - Saturation model", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.show()
    print("Graph displayed. Close the window to exit.")


if __name__ == "__main__":
    main()