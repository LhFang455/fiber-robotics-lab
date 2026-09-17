"""Session-scoped presentation adapter for the verified Streamlit 1.58 API.

Text is translated after widget IDs and model values are established. Selectable
widgets use the supported format_func boundary. Original messages are never
mutated, so Chinese sessions and cached source figures remain unchanged.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import replace
from functools import lru_cache, wraps

import pyarrow as pa
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from . import render_scope, math_labels, english_plot_text
from .i18n import english, localize_download, translate_tree
from .i18n_html import localize_data_url, localize_html

_PATCHED = False
_SERDES_PATCHED = False
_TEXT_FIELDS = {"body", "label", "help", "title", "text", "caption", "description", "placeholder",
                "options", "captions", "doc_string", "message"}


def language():
    ctx = get_script_run_ctx(suppress_warning=True)
    if ctx is None or not getattr(ctx, "_fiber_i18n", False):
        return "zh"
    return ctx.session_state["ui_language"] if "ui_language" in ctx.session_state else "zh"


@lru_cache(maxsize=32)
def _arrow_bytes(data):
    if not data:
        return data
    table = pa.ipc.open_stream(data).read_all()
    names = [english(name) for name in table.column_names]
    arrays = []
    for column in table.columns:
        if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            arrays.append(pa.chunked_array([pa.array([english(v) if v is not None else None for v in chunk.to_pylist()], type=chunk.type)
                                           for chunk in column.chunks]))
        else:
            arrays.append(column)
    metadata = dict(table.schema.metadata or {})
    if b"pandas" in metadata:
        info = json.loads(metadata[b"pandas"])
        for column in info.get("columns", []):
            for field in ("name", "field_name"):
                if isinstance(column.get(field), str):
                    column[field] = english(column[field])
        info["index_columns"] = [english(v) if isinstance(v, str) else v for v in info.get("index_columns", [])]
        metadata[b"pandas"] = json.dumps(info, ensure_ascii=False).encode()
    result = pa.Table.from_arrays(arrays, names=names).replace_schema_metadata(metadata)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, result.schema) as writer:
        writer.write_table(result)
    return sink.getvalue().to_pybytes()


@lru_cache(maxsize=96)
def _plot_spec(spec, locale="en"):
    data = json.loads(spec)
    if locale == "en":
        data = translate_tree(data, skip={"customdata", "ids", "uid", "uirevision"})
        data = english_plot_text.format_text(data)
    return json.dumps(math_labels.plot_labels(data), ensure_ascii=False)


def _walk(proto):
    name = proto.DESCRIPTOR.name
    fields = proto.DESCRIPTOR.fields_by_name
    if name == "PlotlyChart":
        proto.spec = _plot_spec(proto.spec)
        return
    if name == "Html":
        proto.body = localize_html(proto.body)
        return
    if name == "IFrame":
        proto.src = localize_data_url(proto.src)
        if proto.srcdoc:
            proto.srcdoc = localize_html(proto.srcdoc)
        return
    if "arrow_data" in fields:
        arrow = proto.arrow_data
        arrow.data = _arrow_bytes(arrow.data)
        if arrow.HasField("styler"):
            arrow.styler.display_values = _arrow_bytes(arrow.styler.display_values)
            arrow.styler.caption = english(arrow.styler.caption)
        if "columns" in fields and proto.columns:
            proto.columns = json.dumps(translate_tree(json.loads(proto.columns), keys=True), ensure_ascii=False)
        if "column_order" in fields:
            proto.column_order[:] = [english(v) for v in proto.column_order]
        return
    if "id" in fields and proto.id.endswith("-language_toggle"):
        return
    for field, value in proto.ListFields():
        if field.type == field.TYPE_MESSAGE:
            if field.is_repeated:
                for child in value:
                    _walk(child)
            else:
                _walk(value)
        elif field.type == field.TYPE_STRING:
            visible = field.name in _TEXT_FIELDS or (name == "Metric" and field.name in {"value", "delta"})
            if visible:
                if field.is_repeated:
                    value[:] = [english(v) for v in value]
                else:
                    setattr(proto, field.name, english(value))


def localize_message(message):
    localized = type(message)()
    localized.CopyFrom(message)
    _walk(localized)
    localized.ClearField("hash")
    return localized


def _selection_serdes():
    from streamlit.elements.widgets.selectbox import SelectboxSerde
    from streamlit.elements.widgets.radio import RadioSerde
    from streamlit.elements.widgets.multiselect import MultiSelectSerde
    return SelectboxSerde, RadioSerde, MultiSelectSerde


def _selection_label(serde, value):
    """Map either language's display label to the current serializer's label."""
    if not isinstance(value, str):
        return value
    if value in serde.formatted_option_to_option_index:
        return value
    translated = english(value)
    return next((label for label in serde.formatted_options
                 if english(label) == translated), value)


def _repair_selection_state(ctx):
    """Upgrade live widget metadata and repair labels left in canonical state.

    A browser can send a label from the preceding language after a rerender.
    Streamlit otherwise treats an unknown label as a new string option, even
    when the application expects a numeric sensor index.
    """
    global _SERDES_PATCHED
    classes = _selection_serdes()
    if not _SERDES_PATCHED:
        for cls in classes:
            original = cls.deserialize
            def wrap(fn):
                @wraps(fn)
                def deserialize(self, value):
                    labels = [_selection_label(self, item) for item in value] if isinstance(value, list) else _selection_label(self, value)
                    if labels != value:
                        ctx = get_script_run_ctx(suppress_warning=True)
                        if ctx is not None:
                            pending = getattr(ctx, "_fiber_selection_refresh", set())
                            pending.add(id(self))
                            ctx._fiber_selection_refresh = pending
                    return fn(self, labels)
                return deserialize
            cls.deserialize = wrap(original)
        _SERDES_PATCHED = True
    # Existing bound methods survive code reloads, so update them explicitly.
    widgets = ctx.session_state._state._new_widget_state
    for widget_id, metadata in list(widgets.widget_metadata.items()):
        serde = getattr(metadata.deserializer, "__self__", None)
        if not isinstance(serde, classes):
            continue
        widgets.set_widget_metadata(replace(metadata, deserializer=serde.deserialize))
        try:
            value = ctx.session_state[widget_id]
        except KeyError:
            continue
        pending = getattr(ctx, "_fiber_selection_refresh", set())
        needs_refresh = id(serde) in pending
        decoded = value
        if isinstance(value, str) or (isinstance(value, list) and all(isinstance(item, str) for item in value)):
            decoded = serde.deserialize(value)
        # A delayed frontend label can already have been decoded to the right
        # model value. Still echo the current label, even without a locale change.
        if decoded != value or needs_refresh:
            state = ctx.session_state._state
            key = state._key_id_mapper.get_key_from_id(widget_id)
            ctx.session_state[key] = decoded
        getattr(ctx, "_fiber_selection_refresh", set()).discard(id(serde))


def _patch_widgets():
    global _PATCHED
    if _PATCHED:
        return
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.elements.widgets import button as button_module

    for name in ("_selectbox", "_radio", "_select_slider", "_multiselect"):
        original = getattr(DeltaGenerator, name)
        signature = inspect.signature(original)
        def wrap(fn, sig):
            @wraps(fn)
            def formatted(self, *args, **kwargs):
                locale = language()
                bound = sig.bind_partial(self, *args, **kwargs)
                key = bound.arguments.get("key")
                # A formatter change does not mark an unchanged selection as a
                # frontend update. Reassign its canonical value before mounting
                # so Streamlit sends set_value and the newly formatted raw_value.
                if key is not None:
                    locales = st.session_state.setdefault("_selection_locales", {})
                    if locales.get(key) != locale and key in st.session_state:
                        st.session_state[key] = st.session_state[key]
                    locales[key] = locale
                if locale == "en":
                    base = bound.arguments.get("format_func", str)
                    bound.arguments["format_func"] = lambda value: english(str(base(value)))
                return fn(*bound.args, **bound.kwargs)
            return formatted
        setattr(DeltaGenerator, name, wrap(original, signature))
    original_chart = DeltaGenerator.plotly_chart
    chart_signature = inspect.signature(original_chart)
    @wraps(original_chart)
    def localized_chart(self, *args, **kwargs):
        if not render_scope.visible():
            return None
        if render_scope.visible():
            import plotly.io
            import plotly.tools
            bound = chart_signature.bind_partial(self, *args, **kwargs)
            figure = plotly.tools.return_figure_from_figure_or_data(
                bound.arguments["figure_or_data"], validate_figure=True)
            # Translate before Streamlit computes the chart ID. Otherwise its
            # frontend figure cache can restore a figure from the other language.
            bound.arguments["figure_or_data"] = json.loads(
                _plot_spec(plotly.io.to_json(figure, validate=False), language()))
            return original_chart(*bound.args, **bound.kwargs)
        return original_chart(self, *args, **kwargs)
    DeltaGenerator.plotly_chart = localized_chart
    st.plotly_chart = localized_chart.__get__(st._main, DeltaGenerator)

    original_file = button_module.marshall_file
    @wraps(original_file)
    def localized_file(coordinates, data, proto_download_button, mimetype, file_name=None):
        data = localize_download(data, mimetype, file_name, language=language())
        return original_file(coordinates, data, proto_download_button, mimetype, file_name)
    button_module.marshall_file = localized_file
    _PATCHED = True


def install():
    ctx = get_script_run_ctx(suppress_warning=True)
    if ctx is None:
        return
    _repair_selection_state(ctx)
    if "ui_language" not in st.session_state:
        st.session_state.ui_language = "en" if st.query_params.get("lang") == "en" else "zh"
    if not getattr(ctx, "_fiber_i18n", False):
        original = ctx.enqueue
        def enqueue(message):
            localized = localize_message(message) if language() == "en" else type(message)()
            if language() != "en":
                localized.CopyFrom(message)
            math_labels.message_labels(localized)
            localized.ClearField("hash")
            original(localized)
        ctx.enqueue = enqueue
        ctx._fiber_i18n = True
    _patch_widgets()


def switch_language():
    st.session_state.ui_language = "en" if st.session_state.ui_language == "zh" else "zh"
    st.query_params["lang"] = st.session_state.ui_language


def language_switch():
    st.button("英文" if language() == "zh" else "Chinese (Simplified)", key="language_toggle",
              on_click=switch_language, help="Switch to Simplified Chinese" if language() == "en" else "切换为英文", width="content")


def fragment(function):
    """Install the presentation adapter for a new fragment-only script context."""
    @st.fragment
    @wraps(function)
    def localized(*args, **kwargs):
        ctx = get_script_run_ctx(suppress_warning=True)
        if ctx is not None and not getattr(ctx, "_fiber_i18n", False):
            install()
        return function(*args, **kwargs)
    return localized
