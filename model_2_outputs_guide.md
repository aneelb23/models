# Model 2 Outputs Guide

Overview of outputs from `model_2.py` (Marketing Mix Model with Adstock, Hill saturation, and Calendar effects).

---

## Executive Summary

| Output | What It Is | So What? |
|--------|------------|----------|
| **Contribution Summary** | Reservations attributed to each channel and calendar effect | Channel priorities and budget allocation |
| **Contributions Full** | Day-by-day channel impact | Investigate spikes/dips on specific dates |
| **Channel Contribution Chart** | Channel mix over time | Trends in mix and performance |
| **Response Curves** | Spend vs reservations by channel | Saturation (flat = over-spent; steep = opportunity) |
| **Actual vs Predicted** | Model fit vs real data | Model reliability |
| **Budget Optimization** | Recommended January spend by channel | Reallocate for more reservations at same total spend |

**Takeaway:** The model attributes reservations to channels, shows saturation, and recommends budget reallocation.

---

## Package

Uses **Google LightweightMMM** when installed (`pip install lightweight-mmm`). Otherwise uses a custom scipy-based MMM. Outputs are the same.

---

## Output Files

### model_2_contribution_summary.csv
Summary of Total Reservations and Share % by factor (Baseline, channels, calendar). Use it to see which channels drive the most reservations and their relative importance.

### model_2_contributions_full.csv
Day-by-day breakdown with Date, actual Reservations, channel contributions, and Predicted. Use it to investigate specific dates, spikes, or dips and see which channels drove performance.

### model_2_response_curves.csv
Spend vs predicted Reservations by channel across a range of spend levels. Use it to compare efficiency and identify where channels saturate (diminishing returns).

### channel_contribution_chart.png
Stacked area chart of channel contributions over time with actual reservations overlaid. Use it to visualize channel mix trends and how well the model tracks actuals.

### model_2_response_curves_chart.png
Grid of response curves, one subplot per channel, with actual spend points. Use it to check saturation and efficiency per channel against actual data.

### model_2_response_curves_all.png
All channel response curves on one chart. Use it to compare efficiency and saturation across channels in a single view.

### model_2_actual_vs_predicted.png
Time series of actual vs predicted reservations. Use it to assess model fit; gaps indicate over- or under-prediction in that period.

### budget_optimization_january.csv
Actual vs optimized spend by channel for January. Use it to see recommended reallocations to increase reservations at the same total budget.

### budget_optimization_january_chart.png
Bar chart comparing actual vs optimized spend by channel. Use it to quickly see which channels to increase (positive) or decrease (negative).

---

## Key Terms

| Term | Meaning |
|------|---------|
| **Total Reservations** | Reservations attributed to that factor over the period |
| **Share %** | % of total predicted from that factor (sums to 100%) |
| **Response curve** | How reservations change with spend (steep = efficient, flat = saturated) |

---

## Budget Optimization

**budget_optimization.py** – Reallocates January spend to maximize reservations at the same total budget.

- **Outputs:** budget_optimization_january.csv, budget_optimization_january_chart.png
- **Run:** `python budget_optimization.py` (after model_2)
- **Read:** Negative difference = cut; positive = increase

---

## Review Checklist

1. Contribution summary – Top channels, organic %
2. Response curves – Saturation (over-spent?)
3. Budget optimization – Reallocation upside
