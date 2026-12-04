"""Reviewed copy translated only at presentation boundaries."""
from __future__ import annotations

import json
import inspect
import csv
import io
import re
from functools import lru_cache
from pathlib import Path

CJK = re.compile(r"[\u3400-\u9fff]")
PLACEHOLDER = re.compile(r"\{(\d+)\}")
LOCALES = Path(__file__).with_name("locales")


@lru_cache(maxsize=1)
def catalog():
    result = {}
    for path in sorted(LOCALES.glob("*_en.json")):
        result.update(json.loads(path.read_text(encoding="utf-8")))
    for source, target in list(result.items()):
        result.setdefault(inspect.cleandoc(source), inspect.cleandoc(target))
        result.setdefault(source.strip(), target.strip())
    printf = re.compile(r"%(?:[-+0 #]*\d*(?:\.\d+)?)?[dfs]")
    for source, target in list(result.items()):
        source_tokens, target_tokens = printf.findall(source), printf.findall(target)
        if source_tokens and source_tokens == target_tokens:
            def numbered(text):
                indices = iter(range(len(source_tokens)))
                return printf.sub(lambda m: "{" + str(next(indices)) + "}", text)
            result.setdefault(numbered(source), numbered(target))
    expression = re.compile(r"\$\{(?:[^{}]|\{[^{}]*\})*\}")
    for source, target in list(result.items()):
        tokens = expression.findall(source)
        if tokens and all(token in target for token in tokens):
            for index, token in enumerate(dict.fromkeys(tokens)):
                source = source.replace(token, "{" + str(index) + "}")
                target = target.replace(token, "{" + str(index) + "}")
            result.setdefault(source, target)
    return result


@lru_cache(maxsize=1)
def _rules():
    entries = catalog()
    literals = {s: t for s, t in entries.items() if not PLACEHOLDER.search(s) and len(CJK.findall(s)) >= 2}
    union = re.compile("|".join(re.escape(k) for k in sorted(literals, key=len, reverse=True))) if literals else None
    templates = []
    for source, target in entries.items():
        matches = list(PLACEHOLDER.finditer(source))
        if not matches or not CJK.search(source):
            continue
        parts = []
        cursor = 0
        known = set()
        for match in matches:
            parts.append(re.escape(source[cursor:match.start()]))
            name = "v" + match[1]
            parts.append(f"(?P={name})" if name in known else f"(?P<{name}>.*?)")
            known.add(name)
            cursor = match.end()
        parts.append(re.escape(source[cursor:]))
        templates.append((source[:matches[0].start()], re.compile("".join(parts)), target))
    templates.sort(key=lambda item: len(item[0]), reverse=True)
    return literals, union, templates


@lru_cache(maxsize=32768)
def english(text: str) -> str:
    if not CJK.search(text):
        return text
    exact = catalog().get(text)
    if exact is not None:
        return exact
    literals, union, templates = _rules()
    for prefix, pattern, target in templates:
        if prefix and not text.startswith(prefix):
            continue
        match = pattern.fullmatch(text)
        if match:
            return PLACEHOLDER.sub(lambda m: english(match.group("v" + m[1])), target)
    # Translate report lines before shorter sentence fragments can consume them.
    # Whole multi-line entries and formatted blocks have already matched above.
    if "\n" in text:
        block = union.sub(lambda m: literals[m[0]], text) if union else text
        if not CJK.search(block):
            return block
        return "\n".join(english(line) for line in text.split("\n"))
    # Match reviewed sentence fragments inside concatenated captions. A concrete
    # Chinese phrase and a literal ending prevent unbounded placeholder matches.
    for prefix, pattern, target in templates:
        if len(CJK.findall(pattern.pattern)) < 4 or pattern.pattern.endswith(".*?)"):
            continue
        match = pattern.search(text)
        if match and (match.start() > 0 or match.end() < len(text)):
            middle = PLACEHOLDER.sub(lambda m: english(match.group("v" + m[1])), target)
            return english(text[:match.start()]) + middle + english(text[match.end():])
    replaced = union.sub(lambda m: literals[m[0]], text) if union else text
    return replaced


def translate(text, language="en"):
    return english(text) if language == "en" and isinstance(text, str) else text


def canonical(text, candidates):
    if text in candidates:
        return text
    return next((value for value in candidates if english(value) == text), text)


def translate_tree(value, *, keys=False, skip=()):
    if isinstance(value, str):
        return english(value)
    if isinstance(value, list):
        return [translate_tree(v, keys=keys, skip=skip) for v in value]
    if isinstance(value, dict):
        return {(english(k) if keys else k): (v if k in skip else translate_tree(v, keys=keys, skip=skip))
                for k, v in value.items()}
    return value


def localize_download(data, mimetype=None, filename=None, *, language="en"):
    """JSON settings retain their canonical enums for re-import in either language."""
    if language != "en" or (mimetype and "json" in mimetype) or (filename and str(filename).endswith(".json")):
        return data
    if not isinstance(data, (str, bytes)):
        return data
    try:
        text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
    except UnicodeDecodeError:
        return data
    if (mimetype and "csv" in mimetype) or (filename and str(filename).endswith(".csv")):
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\r\n" if "\r\n" in text else "\n")
        for row in csv.reader(io.StringIO(text, newline="")):
            writer.writerow([english(cell) for cell in row])
        translated = output.getvalue()
    else:
        translated = english(text)
    if isinstance(data, bytes):
        return translated.encode("utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8")
    return translated
