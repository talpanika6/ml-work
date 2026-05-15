"""Download price data for all tickers and the market benchmark."""
import os
import re
import pandas as pd
import yfinance as yf
from config import TICKERS, BENCHMARK, START_DATE, END_DATE, PRICES_DIR

os.makedirs(PRICES_DIR, exist_ok=True)

all_tickers = TICKERS + [BENCHMARK]
print(f"Downloading prices for {all_tickers}...")
raw = yf.download(all_tickers, start=START_DATE, end=END_DATE, auto_adjust=True, progress=True)

for ticker in all_tickers:
    try:
        df = raw.xs(ticker, axis=1, level=1)[["Close"]].copy()
    except KeyError:
        print(f"  [WARN] {ticker}: not found.")
        continue
    df = df.ffill(limit=3)
    df["log_return"] = (df["Close"] / df["Close"].shift(1)).apply(lambda x: __import__("math").log(x) if x > 0 else float("nan"))
    df.to_parquet(f"{PRICES_DIR}/{ticker}.parquet")
    print(f"  {ticker}: {len(df)} rows")

# Build event date index from transcript filenames
import glob
transcript_files = glob.glob("data/transcripts/*.txt")
events = []
for fn in transcript_files:
    base = os.path.basename(fn).replace(".txt", "")
    parts = base.split("_")
    if len(parts) >= 2:
        ticker = parts[0]
        date_str = parts[1]
        try:
            event_date = pd.to_datetime(date_str, format="%Y%m%d")
            events.append({"ticker": ticker, "event_date": event_date, "file": fn})
        except Exception:
            pass

if events:
    events_df = pd.DataFrame(events)
    events_df.to_csv("data/events.csv", index=False)
    print(f"\nBuilt events.csv with {len(events_df)} events.")
else:
    print("[WARN] No events parsed from transcript filenames. Check file naming.")
