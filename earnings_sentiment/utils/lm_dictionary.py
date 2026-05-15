import re
import pandas as pd


def load_lm_dict(path: str) -> dict[str, set[str]]:
    """Load Loughran-McDonald master dictionary CSV. Returns category → word set."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    word_col = "Word"
    categories = {
        "positive": "Positive",
        "negative": "Negative",
        "uncertain": "Uncertainty",
        "litigious": "Litigious",
    }
    result = {}
    for key, col in categories.items():
        if col in df.columns:
            words = df.loc[df[col] != 0, word_col].str.upper().tolist()
            result[key] = set(words)
        else:
            result[key] = set()
    return result


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z]+\b", text.upper())


def score_lm(text: str, lm_dict: dict[str, set[str]]) -> dict[str, float]:
    tokens = _tokenize(text)
    n = max(len(tokens), 1)
    pos = sum(1 for t in tokens if t in lm_dict.get("positive", set()))
    neg = sum(1 for t in tokens if t in lm_dict.get("negative", set()))
    unc = sum(1 for t in tokens if t in lm_dict.get("uncertain", set()))
    lit = sum(1 for t in tokens if t in lm_dict.get("litigious", set()))
    net = (pos - neg) / (pos + neg + 1)
    return {
        "lm_pos_count": pos,
        "lm_neg_count": neg,
        "lm_net_score": net,
        "lm_uncertainty_ratio": unc / n,
        "lm_litigious_ratio": lit / n,
    }
