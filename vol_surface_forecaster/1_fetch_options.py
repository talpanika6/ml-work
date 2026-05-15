"""Fetch SPY options chain snapshot and save as parquet."""
import os
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date
from config import TICKERS, MIN_VOLUME, MIN_OPEN_INTEREST, OPTION_TYPE, RAW_CHAINS_DIR

os.makedirs(RAW_CHAINS_DIR, exist_ok=True)

today_str = date.today().isoformat()

for ticker_sym in TICKERS:
    ticker = yf.Ticker(ticker_sym)
    S0 = ticker.fast_info["last_price"]
    expirations = ticker.options

    records = []
    for exp in expirations:
        try:
            chain = ticker.option_chain(exp)
        except Exception as e:
            print(f"  [WARN] {ticker_sym} {exp}: {e}")
            continue

        df_calls = chain.calls if OPTION_TYPE in ("call", "both") else pd.DataFrame()
        df_puts = chain.puts if OPTION_TYPE in ("put", "both") else pd.DataFrame()
        frames = [f for f in [df_calls, df_puts] if not f.empty]
        if not frames:
            continue
        df = pd.concat(frames)
        df["option_type"] = (["call"] * len(df_calls) + ["put"] * len(df_puts))[:len(df)]
        df["expiry"] = exp
        records.append(df)

    if not records:
        print(f"  [WARN] {ticker_sym}: no chains fetched.")
        continue

    all_chains = pd.concat(records, ignore_index=True)

    # Filter by volume and open interest
    all_chains = all_chains[
        (all_chains["volume"].fillna(0) >= MIN_VOLUME) &
        (all_chains["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)
    ]

    # Compute mid-price and derived fields
    all_chains["mid_price"] = (all_chains["bid"] + all_chains["ask"]) / 2
    all_chains["moneyness"] = all_chains["strike"] / S0
    expiry_dates = pd.to_datetime(all_chains["expiry"])
    all_chains["tau"] = (expiry_dates - pd.Timestamp(today_str)).dt.days / 365

    # Drop zero-bid options (illiquid / crossed market)
    all_chains = all_chains[all_chains["bid"] > 0]
    all_chains["S0"] = S0

    out_path = f"{RAW_CHAINS_DIR}/{today_str}_{ticker_sym}.parquet"
    all_chains.to_parquet(out_path, index=False)
    print(f"  {ticker_sym}: {len(all_chains)} options across {len(expirations)} expiries → {out_path}")

print("Done.")
