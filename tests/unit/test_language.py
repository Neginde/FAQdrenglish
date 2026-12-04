"""Language detection tests."""

import pytest

from app.domain.language import Language, detect_language, detect_language_enum


@pytest.mark.parametrize(
    "text,expected",
    [
        # Pure Persian
        ("سلام خوبی؟", "Persian"),
        ("میخوام ثبت نام کنم", "Persian"),
        # Pure English
        ("Hello how are you?", "English"),
        ("I want to enroll my son", "English"),
        # Pinglish
        ("salam chetori", "Persian"),
        ("mikham sabt nam konam", "Persian"),
        # Mixed
        ("میخوام کلمه hello رو یاد بگیرم", "Persian"),
        ("I want to learn the word سلام", "English"),
        # Ambiguous
        ("hi", None),
        ("12345", None),
        ("!!!", None),
        ("", "Persian"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_detect_language_enum():
    assert detect_language_enum("سلام") == Language.PERSIAN
    assert detect_language_enum("hello") == Language.ENGLISH
    assert detect_language_enum("hi") is None
