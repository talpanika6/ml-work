"""Compute CARs for each earnings event and merge with sentiment scores."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.event_study import compute_market_model_params, compute_car, t_stat_car
from config import EVENT_WINDOWS, ESTIMATION_WINDOW, BENCHMARK, PRICES_DIR, SCORES_DIR

os.makedirs("plots", exist_ok=True)

events_df = pd.read_csv("data/events.csv", parse_dates=["event_date"])
finbert_df = pd.read_parquet(f"{SCORES_DIR}/finbert_scores.parquet")
lm_df = pd.read_parquet(f"{SCORES_DIR}/lm_scores.parquet")

# Merge sentiment into events by file base name
events_df["file"] = events_df.apply(
    lambda r: f"{r['ticker']}_{r['event_date'].strftime('%Y%m%d')}", axis=1)
events_df = events_df.merge(finbert_df, on="file", how="left")
events_df = events_df.merge(lm_df, on="file", how="left")

mkt = pd.read_parquet(f"{PRICES_DIR}/{BENCHMARK}.parquet")["log_return"].dropna()

results = []
for _, row in events_df.iterrows():
    ticker = row["ticker"]
    event_date = row["event_date"]

    price_path = f"{PRICES_DIR}/{ticker}.parquet"
    if not os.path.exists(price_path):
        continue

    stock_ret = pd.read_parquet(price_path)["log_return"].dropna()

    # Align dates
    try:
        event_loc = stock_ret.index.get_loc(event_date, method="nearest")
    except (KeyError, TypeError):
        continue

    est_start = max(0, event_loc - ESTIMATION_WINDOW - 5)
    est_end = event_loc - 1
    if est_end - est_start < 30:
        continue

    stock_est = stock_ret.iloc[est_start:est_end + 1].values
    mkt_est = mkt.reindex(stock_ret.iloc[est_start:est_end + 1].index).ffill().values
    alpha, beta = compute_market_model_params(stock_est, mkt_est, len(stock_est))

    record = {**row.to_dict()}
    for window in EVENT_WINDOWS:
        ev_start = event_loc
        ev_end = min(event_loc + window, len(stock_ret) - 1)
        stock_ev = stock_ret.iloc[ev_start:ev_end + 1].values
        mkt_ev = mkt.reindex(stock_ret.iloc[ev_start:ev_end + 1].index).ffill().values
        if len(stock_ev) < window:
            record[f"CAR_{window}"] = np.nan
        else:
            record[f"CAR_{window}"] = compute_car(stock_ev, mkt_ev, alpha, beta, 0, window - 1)
    results.append(record)

all_events = pd.DataFrame(results)
all_events.to_parquet(f"{SCORES_DIR}/all_events.parquet", index=False)
print(f"Event study complete: {len(all_events)} events")

# Plot CAR by FinBERT sentiment tercile
all_events = all_events.dropna(subset=["net_score"])
all_events["tercile"] = pd.qcut(all_events["net_score"], 3, labels=["Negative", "Neutral", "Positive"])

fig, ax = plt.subplots(figsize=(10, 5))
for tercile, color in zip(["Positive", "Neutral", "Negative"], ["green", "gray", "red"]):
    grp = all_events[all_events["tercile"] == tercile]
    means = [grp[f"CAR_{w}"].mean() for w in EVENT_WINDOWS]
    stds = [grp[f"CAR_{w}"].std() / max(len(grp) ** 0.5, 1) for w in EVENT_WINDOWS]
    ax.plot(EVENT_WINDOWS, means, marker="o", color=color, label=f"FinBERT {tercile}")
    ax.fill_between(EVENT_WINDOWS,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15, color=color)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Days After Earnings Call")
ax.set_ylabel("Cumulative Abnormal Return")
ax.set_title("CAR by FinBERT Sentiment Tercile")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/car_by_sentiment_tercile.png", dpi=150)
print("Saved: plots/car_by_sentiment_tercile.png")

# Print t-stats
for window in EVENT_WINDOWS:
    for tercile in ["Positive", "Negative"]:
        grp = all_events[all_events["tercile"] == tercile][f"CAR_{window}"].dropna().values
        t = t_stat_car(grp)
        print(f"  CAR_{window} | {tercile}: mean={grp.mean():.4f}, t={t:.3f}, n={len(grp)}")
