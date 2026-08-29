import re

# Matches common clause-numbering prefixes like "1.", "1.2", "(a)", "iv)"
_NUMBERING_RE = re.compile(
    r"^\s*(\(?[0-9]+(\.[0-9]+)*\)?[.)]?|\(?[a-zA-Z]\)|\(?[ivxIVX]+\)?[.)])\s+"
)

_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize a single clause: strip numbering, collapse whitespace."""
    if not text:
        return ""
    text = text.replace("\n", " ").replace("\r", " ")
    text = _NUMBERING_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def split_into_clauses(document_text: str, min_length: int = 20) -> list[str]:
    """
    Split a raw contract (or a pasted block of several clauses) into
    individual clause strings.

    Strategy (simple on purpose for the MVP):
      1. Split on blank lines / newlines first (contracts are usually
         already broken into numbered paragraphs).
      2. If a resulting block is still long (multiple sentences), split
         it further on ". " sentence boundaries.
      3. Drop fragments shorter than `min_length` characters (headers,
         page numbers, stray artifacts).
    """
    if not document_text or not document_text.strip():
        return []

    # Step 1: split on one-or-more newlines
    raw_blocks = re.split(r"\n+", document_text)

    clauses: list[str] = []
    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue

        cleaned = clean_text(block)
        if not cleaned:
            continue

        # Step 2: if the block contains multiple sentences, split further
        sentences = re.split(r"(?<=[.;])\s+(?=[A-Z(])", cleaned)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) >= min_length:
                clauses.append(sentence)

    return clauses


def clean_batch(texts: list[str]) -> list[str]:
    """Clean a list of clause strings (used by the training pipeline)."""
    return [clean_text(t) for t in texts]
