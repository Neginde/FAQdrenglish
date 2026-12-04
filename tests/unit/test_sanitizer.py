"""Sanitizer tests."""

import pytest

from app.domain.sanitizer import sanitize


@pytest.mark.parametrize(
    "inp,expected",
    [
        ("**bold** text", "bold text"),
        ("## heading", "heading"),
        ("* item 1\n* item 2", "• item 1\n• item 2"),
        ("</knowledge>answer", "answer"),
        ("<child_message>hello</child_message>", "hello"),
        ("normal text", "normal text"),
    ],
)
def test_sanitize(inp, expected):
    assert sanitize(inp) == expected
