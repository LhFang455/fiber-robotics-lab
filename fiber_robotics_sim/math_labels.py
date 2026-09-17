"""Typeset known physical symbols at presentation boundaries only."""
import re
from functools import lru_cache

SYMBOL = re.compile(r"(?<![A-Za-z0-9_])(?:F[xyz]|S[0-3]|[εσ](?:xx|yy|zz))(?![A-Za-z0-9_])")
PROTECTED = re.compile(r"(```[\s\S]*?```|`[^`]*`|\$\$[\s\S]*?\$\$|\$[^$\n]*\$)")


@lru_cache(maxsize=2048)
def typeset(text, html=False):
    def symbol(match):
        value = match[0]
        base, sub = value[0], value[1:]
        if html:
            return f"{base}<sub>{sub}</sub>"
        base = {"ε": r"\varepsilon", "σ": r"\sigma"}.get(base, base)
        return f"${base}_{{{sub}}}$"
    return "".join(part if i % 2 else SYMBOL.sub(symbol, part)
                   for i, part in enumerate(PROTECTED.split(text)))


def plot_labels(value, field=""):
    # Only visible text: coordinates, customdata, IDs and trace keys remain intact.
    if isinstance(value, dict):
        return {key: plot_labels(item, key) for key, item in value.items()}
    if isinstance(value, list):
        return [plot_labels(item, field) for item in value]
    if isinstance(value, str) and field in {"text", "name", "title", "ticktext", "hovertext", "hovertemplate"}:
        return typeset(value, html=True)
    return value


def message_labels(proto):
    name = proto.DESCRIPTOR.name
    if name in {"Html", "IFrame", "Code", "Json", "PlotlyChart", "Arrow"}:
        return
    for field, value in proto.ListFields():
        if field.type == field.TYPE_MESSAGE:
            for child in value if field.is_repeated else [value]:
                message_labels(child)
        elif field.type == field.TYPE_STRING and not field.is_repeated:
            if field.name in {"label", "help"} or (name in {"Markdown", "Alert"} and field.name == "body"):
                setattr(proto, field.name, typeset(value))
