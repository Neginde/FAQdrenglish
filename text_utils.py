import re
import unicodedata

# حروف و ارقام عربی -> فارسی
_CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
    "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
})
# ارقام فارسی -> لاتین (برای امبدینگ و جستجو)
_FA2EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")   # اعراب، تشدید، کشیده
_INVISIBLE = re.compile(r"[\u200e\u200f\u200d\u202a-\u202e\u2066-\u2069\ufeff]")  # نیم‌فاصله \u200c حفظ می‌شود


def normalize_text(text: str) -> str:
    """نرمال‌سازی متن برای ذخیره و نمایش. خط‌جدیدها حفظ می‌شوند."""
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    text = _DIACRITICS.sub("", text)
    text = _INVISIBLE.sub("", text)
    lines = [re.sub(r"[ \t\u00a0]+", " ", l).strip() for l in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +([؟!?،.:؛])", r"\1", text)                       # فاصلهٔ قبل از علامت
    text = re.sub(r"(?<=[آ-ی])([.؟!])(?=[آ-ی])", r"\1 ", text)          # فاصلهٔ بعد از نقطه (فارسی)
    text = re.sub(r"(?<=[a-z])([.!?])(?=[A-Z])", r"\1 ", text)          # فاصلهٔ بعد از نقطه (انگلیسی)
    text = re.sub(r"(?<=[آ-ی]) (ها|های)(?![آ-ی])", "\u200c\\1", text)   # "پکیج ها" -> "پکیج‌ها"
    text = re.sub(r"(?<![آ-ی])(ن?می) (?=[آ-ی])", "\\1\u200c", text)     # "می کند" -> "می‌کند"
    return text.strip()


def normalize_query(text: str) -> str:
    """برای امبدینگ و جستجو: مثل بالا + ارقام یکدست (لاتین) + یک‌خطی."""
    text = normalize_text(text).translate(_FA2EN)
    return re.sub(r"\s+", " ", text).strip()
