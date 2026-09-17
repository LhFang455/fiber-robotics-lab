"""Sidebar hierarchy and theme-safe editorial styling."""
import streamlit as st


def render_header():
    st.html('''<style>
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:1.25rem}
.fiber-sidebar-brand{display:flex;align-items:center;gap:12px;padding:8px 0 18px;border-bottom:1px solid #80808045;margin-bottom:4px}
.fiber-sidebar-brand svg{width:37px;height:42px;flex-shrink:0;color:#26858c}
.fiber-sidebar-brand strong{display:block;font-size:19px;line-height:1.35;letter-spacing:.03em}
.fiber-sidebar-brand small{display:block;font-size:12px;line-height:1.6;opacity:.76;margin-top:4px}
[data-testid="stSidebar"] #fiber-appearance-controls{gap:14px;margin:0 0 2px}
[data-testid="stSidebar"] #fiber-appearance-controls button{border:0;border-bottom:2px solid transparent;border-radius:0;padding:5px 0;background:transparent;font-size:12px}
[data-testid="stSidebar"] #fiber-appearance-controls button[aria-pressed=true]{border-bottom-color:#26858c;font-weight:650}
[data-testid="stSidebar"] #fiber-appearance-controls button:hover{border-bottom-color:currentColor}
[data-testid="stSidebar"] .st-key-sidebar_utilities{padding-bottom:10px;border-bottom:1px solid #80808045}
[data-testid="stSidebar"] .st-key-sidebar_utilities button{min-height:28px;padding:3px 0;border:0;border-radius:0;background:transparent;color:inherit}
[data-testid="stSidebar"] .st-key-sidebar_utilities button p{font-size:12px}
[data-testid="stSidebar"] .st-key-sidebar_utilities button:hover{text-decoration:underline;text-underline-offset:4px}
[data-testid="stSidebar"] .st-key-sidebar_navigation{padding-top:6px}
[data-testid="stSidebar"] .st-key-sidebar_measurements{border-top:1px solid #80808045;padding-top:12px}
[data-testid="stSidebar"] h3{font-size:14px;letter-spacing:.04em;margin:0;padding:6px 0;border-left:3px solid #26858c;padding-left:9px}
[data-testid="stSidebar"] [data-testid="stExpander"] details{border:0;border-bottom:1px solid #80808045;border-radius:0;background:transparent}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{padding:8px 0;font-size:13px}
[data-testid="stSidebar"] [data-baseweb="select"]>div{border-radius:5px}
[data-testid="stSidebar"] .st-key-demo_preset button,[data-testid="stSidebar"] .st-key-meeting_return button{min-height:28px;font-size:12px;padding:3px 0}
[data-testid="stSidebar"] button:focus-visible{outline:2px solid #26858c;outline-offset:3px}
@media(pointer:coarse){[data-testid="stSidebar"] .st-key-sidebar_utilities button,[data-testid="stSidebar"] #fiber-appearance-controls button{min-height:40px}}
</style>
<div class="fiber-sidebar-brand">
<svg viewBox="0 0 40 44" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="1.7"><path d="M4 3C4 24 31 12 31 41"/><path d="M12 3C12 23 23 21 23 41"/><path d="M20 3C20 20 8 25 8 41"/></g><g fill="currentColor"><circle cx="8" cy="27" r="2.2"/><circle cx="20" cy="21" r="2.2"/><circle cx="30" cy="32" r="2.2"/></g></svg>
<div><strong>光纤感知实验室</strong><small>从读数到机器人状态</small></div>
</div>''')
