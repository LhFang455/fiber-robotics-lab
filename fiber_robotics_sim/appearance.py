"""Compact shortcuts to the native, session-local Streamlit theme controls."""
from html import escape
from pathlib import Path
import streamlit as st
from . import i18n_streamlit


def render():
    en = i18n_streamlit.language() == "en"
    labels = [("Dark", "Dark" if en else "深色"), ("Light", "Light" if en else "浅色"),
              ("System", "System" if en else "跟随系统")]
    language = "Language: Chinese (Simplified)" if en else "语言：英文"
    fallback = "Please use the theme options in the top-right ⋮ menu." if en else "请使用右上角 ⋮ 菜单中的主题选项。"
    buttons = "".join(f'<button type="button" data-theme="{key}" aria-pressed="false">{label}</button>' for key, label in labels)
    st.html('''<style>
html[data-fiber-light="true"] [data-testid="stCaptionContainer"]{color:#505B66;opacity:1}
#fiber-appearance-controls{display:flex;gap:5px;flex-wrap:wrap;align-items:center}
#fiber-appearance-controls button,.fiber-menu-language button{font:inherit;font-size:13px;line-height:1.3;color:inherit;background:transparent;border:1px solid #80808080;border-radius:7px;padding:5px 9px;cursor:pointer}
#fiber-appearance-controls button[aria-pressed=true]{border:2px solid #ff4b4b;padding:4px 8px;background:#ff4b4b16}
#fiber-appearance-controls button:focus-visible,.fiber-menu-language button:focus-visible{outline:2px solid #ff4b4b;outline-offset:2px}
#fiber-appearance-controls [role=status]:empty{display:none}
#fiber-appearance-controls [role=status]{font-size:12px;flex-basis:100%}
.fiber-menu-language{padding:8px 12px;border-top:1px solid #80808060}
.st-key-language_toggle button{min-height:28px;padding:3px 10px;width:auto}
.st-key-language_toggle button p{font-size:13px}
</style>''' + f'<div id="fiber-appearance-controls" role="group" aria-label="{"Theme" if en else "显示主题"}" data-language-label="{escape(language)}" data-fallback="{escape(fallback)}">{buttons}<span role="status"></span></div>' +
            '<script>' + Path(__file__).with_name("appearance.js").read_text(encoding="utf-8") + '</script>', unsafe_allow_javascript=True)
