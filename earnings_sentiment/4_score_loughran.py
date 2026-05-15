"""Score earnings transcripts with the Loughran-McDonald dictionary baseline."""
import os
import glob
import pandas as pd
from utils.text_utils import clean_transcript
from utils.lm_dictionary import load_lm_dict, score_lm
from config import LM_DICT_PATH, SCORES_DIR

os.makedirs(SCORES_DIR, exist_ok=True)

if not os.path.exists(LM_DICT_PATH):
    print(f"[ERROR] LM dictionary not found at {LM_DICT_PATH}.")
    print("Download from: https://sraf.nd.edu/loughranmcdonald/resources/")
    print("Place the CSV at:", LM_DICT_PATH)
    raise FileNotFoundError(LM_DICT_PATH)

lm_dict = load_lm_dict(LM_DICT_PATH)
print(f"Loaded LM dictionary: {sum(len(v) for v in lm_dict.values())} total words")

transcript_files = sorted(glob.glob("data/transcripts/*.txt"))
records = []
for path in transcript_files:
    base = os.path.basename(path).replace(".txt", "")
    with open(path) as f:
        text = f.read()
    text = clean_transcript(text)
    scores = score_lm(text, lm_dict)
    scores["file"] = base
    records.append(scores)

df = pd.DataFrame(records)
df.to_parquet(f"{SCORES_DIR}/lm_scores.parquet", index=False)
print(f"Saved: {SCORES_DIR}/lm_scores.parquet ({len(df)} records)")
print(df[["file", "lm_net_score"]].describe())
