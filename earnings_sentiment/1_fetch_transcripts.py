"""Download earnings call transcripts from HuggingFace and save as text files."""
import os
from config import TICKERS, TRANSCRIPT_DIR, HF_DATASET

os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

try:
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train", trust_remote_code=True)
    print(f"Loaded dataset: {len(ds)} records")
except Exception as e:
    print(f"[ERROR] Failed to load HuggingFace dataset '{HF_DATASET}': {e}")
    print("Tip: check internet access and that the dataset name is correct.")
    raise

saved = 0
for row in ds:
    ticker = str(row.get("ticker", "")).upper()
    if ticker not in TICKERS:
        continue

    date_str = str(row.get("date", "unknown")).replace("-", "")
    quarter = str(row.get("quarter", "")).replace(" ", "")
    label = f"{ticker}_{date_str}_{quarter}" if quarter else f"{ticker}_{date_str}"
    transcript = row.get("transcript", row.get("text", ""))

    if not transcript or len(transcript) < 100:
        continue

    out_path = f"{TRANSCRIPT_DIR}/{label}.txt"
    with open(out_path, "w") as f:
        f.write(transcript)
    saved += 1

print(f"Saved {saved} transcripts to {TRANSCRIPT_DIR}/")
missing = [t for t in TICKERS if not any(t in fn for fn in os.listdir(TRANSCRIPT_DIR))]
if missing:
    print(f"[WARN] No transcripts found for: {missing}")
    print("Consider downloading additional transcripts manually from The Motley Fool.")
