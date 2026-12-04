"""Output sanitizer — extracted verbatim from search_engine.py.

Strips LLM leakage (context tags), markdown artifacts (bold, headings,
bullet marks), and trailing punctuation runs. Keeps only plain text.
"""

import re

# Context/child tag leaks (LLM should never emit these, but belt-and-suspenders)
_LEAK = re.compile(r"</?\s*(?:knowledge|child_message)\s*>", re.I)

# Markdown bold/italic markers
_BOLD = re.compile(r"\*\*|__")

# Markdown headings (##, ###, ...) at line start
_HEAD = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]*")

# Markdown bullet markers (*, -) → replace with Persian bullet «•»
_BULLET = re.compile(r"(?m)^([ \t]*)\*[ \t]+")

# Trailing punctuation runs (**, __, </tag>)
_TAIL = re.compile(r"(\*+|_+|</?[A-Za-z_]*)$")


def sanitize(text: str) -> str:
    """Remove markdown/leak artifacts from LLM output."""
    text = _LEAK.sub("", text)
    text = _BOLD.sub("", text)
    text = _HEAD.sub("", text)
    text = _BULLET.sub(r"\1• ", text)
    return text


# Backward-compat alias (same name as in search_engine.py)
_sanitize = sanitize
