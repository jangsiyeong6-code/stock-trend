"""Streamlit Markdown turns text between two "~" into strikethrough; escape it for dynamic text."""
import re

_TILDE = re.compile(r"(?<!\\)~")


def no_strike(text):
    """Escape "~" so it prints literally (idempotent: a backslash-tilde is left alone)."""
    return _TILDE.sub(r"\\~", str(text))
