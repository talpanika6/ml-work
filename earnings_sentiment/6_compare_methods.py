"""Compare FinBERT vs LM dictionary: regression, correlation, scatter plots."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import spearmanr
from config import SCORES_DIR, EVENT_WINDOWS

os.makedirs("plots", exist_ok=True)

events = pd.read_parquet(f"{SCORES_DIR}/all_events.parquet")
events = events.dropna(subset=["net_score", "lm_net_score", "CAR_3"])

# OLS regressions for CAR_3
def run_ols(df, score_col, target="CAR_3"):
    X = sm.add_constant(df[[score_col]])
    y = df[target]
    res = sm.OLS(y, X).fit()
    return res

print("=== FinBERT → CAR_3 ===")
res_fb = run_ols(events, "net_score")
print(res_fb.summary())

print("\n=== LM Net Score → CAR_3 ===")
res_lm = run_ols(events, "lm_net_score")
print(res_lm.summary())

# Spearman rank correlation
corr, pval = spearmanr(events["net_score"], events["lm_net_score"])
print(f"\nSpearman(FinBERT, LM): rho={corr:.4f}, p={pval:.4f}")

# Hit rate comparison
for method, col in [("FinBERT", "net_score"), ("LM", "lm_net_score")]:
    hit = ((events[col] > 0) == (events["CAR_3"] > 0)).mean()
    print(f"Hit rate ({method} → CAR_3 sign): {hit:.2%}")

# Scatter: FinBERT vs LM score, colored by CAR_3
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(events["net_score"], events["lm_net_score"],
                c=events["CAR_3"], cmap="RdYlGn", alpha=0.7, s=40)
plt.colorbar(sc, ax=ax, label="CAR_3")
ax.set_xlabel("FinBERT Net Score")
ax.set_ylabel("LM Net Score")
ax.set_title(f"FinBERT vs LM Sentiment (Spearman ρ={corr:.3f})")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/finbert_vs_lm_scatter.png", dpi=150)

# Sentiment vs CAR scatter
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, label in zip(axes, ["net_score", "lm_net_score"], ["FinBERT", "LM"]):
    ax.scatter(events[col], events["CAR_3"], alpha=0.5, s=30)
    m, b = np.polyfit(events[col].fillna(0), events["CAR_3"].fillna(0), 1)
    x_line = np.linspace(events[col].min(), events[col].max(), 100)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=1.5)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel(f"{label} Score")
    ax.set_ylabel("CAR_3")
    ax.set_title(f"{label} Score vs 3-Day CAR")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/sentiment_vs_car.png", dpi=150)
print("Saved: plots/finbert_vs_lm_scatter.png, plots/sentiment_vs_car.png")
