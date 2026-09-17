"""Translate generated HTML/JS text while preserving expressions and geometry."""
from __future__ import annotations

import ast
import base64
import html
import json
import re
from functools import lru_cache

from .i18n import CJK, english, translate_tree

STRINGS = re.compile(r"'(?:(?:\\.)|[^'\\])*'|\"(?:(?:\\.)|[^\"\\])*\"|`(?:(?:\\.)|[^`\\])*`", re.S)
EXPRESSION = re.compile(r"\$\{(?:[^{}]|\{[^{}]*\})*\}")


@lru_cache(maxsize=24)
def localize_js(source):
    def replace(match):
        raw = match[0]
        if not CJK.search(raw):
            return raw
        if raw[0] == "`":
            text = raw[1:-1]
            tokens = list(dict.fromkeys(EXPRESSION.findall(text)))
            for index, token in enumerate(tokens):
                text = text.replace(token, "{" + str(index) + "}")
            text = english(text)
            for index, token in enumerate(tokens):
                text = text.replace("{" + str(index) + "}", "${" + localize_js(token[2:-1]) + "}")
            return "`" + text + "`"
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw
        translated = english(value)
        return json.dumps(translated, ensure_ascii=False).replace("</", "<\\/") if translated != value else raw
    return STRINGS.sub(replace, source)


def _config(value):
    if isinstance(value, dict):
        return {k: localize_data_url(v) if k in {"source", "src"} and isinstance(v, str)
                else _config(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_config(v) for v in value]
    return translate_tree(value)


def localize_data_url(value):
    prefix = "data:text/html;charset=utf-8;base64,"
    if value.startswith(prefix):
        document = base64.b64decode(value[len(prefix):]).decode()
        if document.startswith("<!-- fiber-localized:en -->"):
            return value
        return prefix + base64.b64encode(localize_html(document).encode()).decode()
    return value


@lru_cache(maxsize=24)
def localize_html(document):
    if document.startswith("<!-- fiber-localized:en -->"):
        return document
    document = re.sub(r"data:text/html;charset=utf-8;base64,[A-Za-z0-9+/=]+",
                      lambda m: localize_data_url(m[0]), document)
    scripts = []
    def script(match):
        opening, body, closing = match.groups()
        if "application/json" in opening:
            try:
                body = json.dumps(_config(json.loads(body)), ensure_ascii=False).replace("<", "\\u003c")
            except json.JSONDecodeError:
                body = localize_js(body)
        elif CJK.search(body):
            body = localize_js(body)
        scripts.append(opening + body + closing)
        return f"<!--FIBER_SCRIPT_{len(scripts)-1}-->"
    document = re.sub(r"(<script\b[^>]*>)(.*?)(</script\s*>)", script, document, flags=re.S | re.I)
    document = re.sub(r"(>)([^<>]+)(<)", lambda m: m[1] + html.escape(english(html.unescape(m[2])), quote=False) + m[3], document)
    def attribute(match):
        return match[1] + match[2] + html.escape(english(html.unescape(match[3])), quote=True) + match[2]
    document = re.sub(r"((?:title|aria-label|alt)\s*=\s*)([\"'])(.*?)\2", attribute, document, flags=re.I | re.S)
    document = document.replace('lang="zh-CN"', 'lang="en"').replace('lang="zh"', 'lang="en"')
    for index, content in enumerate(scripts):
        document = document.replace(f"<!--FIBER_SCRIPT_{index}-->", content)
    return "<!-- fiber-localized:en -->" + document
