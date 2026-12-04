"""Text normalization — extracted verbatim from text_utils.py.

Used by both indexing (scripts/build_index.py) and query time (retriever),
so normalization MUST be identical on both sides.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic → Persian characters and digits
_CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
    "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
})

# Persian → Latin digits (for embedding / search)
_FA2EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # tashkeel, tatweel
_INVISIBLE = re.compile(
    r"[\u200e\u200f\u200d\u202a-\u202e\u2066-\u2069\ufeff]"
)  # ZWNJ \u200c preserved


def normalize_text(text: str) -> str:
    """Normalize for storage and display. Newlines preserved."""
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    text = _DIACRITICS.sub("", text)
    text = _INVISIBLE.sub("", text)
    lines = [re.sub(r"[ \t\u00a0]+", " ", l).strip() for l in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +([؟!?،.:؛])", r"\1", text)
    text = re.sub(r"(?<=[آ-ی])([.؟!])(?=[آ-ی])", r"\1 ", text)
    text = re.sub(r"(?<=[a-z])([.!?])(?=[A-Z])", r"\1 ", text)
    text = re.sub(r"(?<=[آ-ی]) (ها|های)(?![آ-ی])", "\u200c\\1", text)
    text = re.sub(r"(?<![آ-ی])(ن?می) (?=[آ-ی])", "\\1\u200c", text)
    return text.strip()


def normalize_query(text: str) -> str:
    """For embedding/search: like above + uniform Latin digits + single line."""
    text = normalize_text(text).translate(_FA2EN)
    return re.sub(r"\s+", " ", text).strip()
