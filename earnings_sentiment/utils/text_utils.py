import re
import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


_BOILERPLATE = re.compile(
    r"(operator[:\s].{0,80}please\s+go\s+ahead|"
    r"this\s+transcript\s+is\s+provided\s+for\s+informational\s+purposes|"
    r"forward.looking\s+statements?|"
    r"\[operator\s+instructions?\]|"
    r"page\s+\d+\s+of\s+\d+|"
    r"\(applause\)|\(laughter\))",
    re.IGNORECASE,
)


def clean_transcript(text: str) -> str:
    text = _BOILERPLATE.sub(" ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def chunk_text(text: str, tokenizer, max_tokens: int = 512, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks that fit within max_tokens."""
    sentences = nltk.sent_tokenize(text)
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        sent_len = len(tokenizer.tokenize(sent))
        if current_len + sent_len > max_tokens and current:
            chunks.append(" ".join(current))
            # Overlap: keep last few sentences
            overlap_sents = []
            overlap_len = 0
            for s in reversed(current):
                sl = len(tokenizer.tokenize(s))
                if overlap_len + sl > overlap:
                    break
                overlap_sents.insert(0, s)
                overlap_len += sl
            current = overlap_sents
            current_len = overlap_len
        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))
    return chunks
