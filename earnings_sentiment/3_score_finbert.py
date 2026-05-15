"""Score earnings transcripts with FinBERT."""
import os
import glob
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax
from utils.text_utils import clean_transcript, chunk_text
from config import FINBERT_MODEL, CHUNK_MAX_TOKENS, CHUNK_OVERLAP, FINBERT_BATCH_SIZE, SCORES_DIR

os.makedirs(SCORES_DIR, exist_ok=True)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Loading {FINBERT_MODEL}...")

tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL).to(device)
model.eval()
LABELS = ["positive", "negative", "neutral"]   # FinBERT label order


def score_chunks(chunks: list[str]) -> dict:
    all_probs = []
    for i in range(0, len(chunks), FINBERT_BATCH_SIZE):
        batch = chunks[i:i + FINBERT_BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=CHUNK_MAX_TOKENS, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = softmax(logits, dim=-1).cpu().numpy()   # (batch, 3)
        # Weight each chunk by its token count
        tok_lens = [len(tokenizer.tokenize(c)) for c in batch]
        for prob, tl in zip(probs, tok_lens):
            all_probs.append((prob, tl))

    total_weight = sum(tl for _, tl in all_probs)
    if total_weight == 0:
        return {"p_pos": 0.33, "p_neg": 0.33, "p_neu": 0.34, "net_score": 0.0, "n_chunks": 0}

    weighted = sum(prob * tl for prob, tl in all_probs) / total_weight
    return {
        "p_pos": float(weighted[LABELS.index("positive")]),
        "p_neg": float(weighted[LABELS.index("negative")]),
        "p_neu": float(weighted[LABELS.index("neutral")]),
        "net_score": float(weighted[LABELS.index("positive")] - weighted[LABELS.index("negative")]),
        "n_chunks": len(chunks),
    }


transcript_files = sorted(glob.glob("data/transcripts/*.txt"))
print(f"Scoring {len(transcript_files)} transcripts...")

records = []
for path in transcript_files:
    base = os.path.basename(path).replace(".txt", "")
    with open(path) as f:
        text = f.read()
    text = clean_transcript(text)
    chunks = chunk_text(text, tokenizer, CHUNK_MAX_TOKENS, CHUNK_OVERLAP)
    if not chunks:
        continue
    scores = score_chunks(chunks)
    scores["file"] = base
    records.append(scores)
    print(f"  {base}: net={scores['net_score']:+.3f}, chunks={scores['n_chunks']}")

df = pd.DataFrame(records)
df.to_parquet(f"{SCORES_DIR}/finbert_scores.parquet", index=False)
print(f"Saved: {SCORES_DIR}/finbert_scores.parquet ({len(df)} records)")
