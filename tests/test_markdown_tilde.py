"""Streamlit Markdown draws a line through text between two "~"; keep "~" out of rendered strings."""
import ast
from pathlib import Path

import pytest

from md_text import no_strike
import drop_model
import equity_search_view

ROOT = Path(__file__).resolve().parent.parent
# app entry point, its pages and every module that produces text those pages show
RENDER_FILES = ["app.py", "ui_style.py", "equity_search_view.py", "price_ranges_view.py", "official_news_view.py", "equity_brief.py",
                "equity_history.py", "equity_market.py", "equity_search.py", "drop_model.py", "analysis.py",
                "official_news.py", "official_news_comparison.py", "news_explain.py", "prediction_eval.py",
                "refresh_status.py", "snapshot_analysis.py", "korean_names.py", "ticker_search.py",
                *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "pages").glob("*.py"))]
# non-Markdown uses: chart number formats ("~" trims zeros), URL-safe characters, the escaper itself
ALLOWED = {"~", ",.4~f", ":/?#@!$&'+,;=%-._~[]", r"([\\\[\]_*<>`$~])"}


def docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def tilde_literals(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
    skip = docstring_nodes(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
                and "~" in node.value and node.value not in ALLOWED):
            yield node.lineno, node.value


def test_no_strike_escapes_tilde_once():
    assert no_strike("1~3%, 2020~2026") == r"1\~3%, 2020\~2026"
    assert no_strike(no_strike("a~b")) == r"a\~b"
    assert no_strike("no tilde") == "no tilde"
    assert no_strike(ValueError("x~y")) == r"x\~y"


def test_equity_markdown_escape_covers_tilde():
    assert "~" not in equity_search_view.escape_markdown("a~b~c").replace(r"\~", "")
    assert "~" not in equity_search_view.html_text("a~b~c")


def test_drop_model_texts_use_dash_for_ranges():
    for text in (drop_model.ACCURACY_LINE, drop_model.SMALL_NOTE, drop_model.RANGE_NOTE, drop_model.range_text(0.2, 0.07)):
        assert "~" not in text


@pytest.mark.parametrize("path", RENDER_FILES)
def test_render_modules_have_no_tilde_string_literals(path):
    assert not list(tilde_literals(path)), f"{path}: use '–' or no_strike() instead of '~' in displayed text"
