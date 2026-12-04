"""text_utils normalization tests."""

import pytest

from app.text_utils import normalize_query, normalize_text


@pytest.mark.parametrize(
    "inp,expected",
    [
        ("كتاب عربي", "کتاب عربی"),  # Arabic → Persian
        ("قیمت ۱۲۳ تومان", "قیمت ۱۲۳ تومان"),  # normalize_text keeps Persian digits
        ("مُعَلِّم", "معلم"),  # diacritics removed
    ],
)
def test_normalize_text(inp, expected):
    assert normalize_text(inp) == expected


def test_normalize_query_converts_digits():
    assert normalize_query("قیمت ۱۲۳ تومان") == "قیمت 123 تومان"


def test_normalize_query_zwnj_preserved():
    # ZWNJ (\u200c) must NOT be stripped
    assert "\u200c" in normalize_query("می‌خواهم")
