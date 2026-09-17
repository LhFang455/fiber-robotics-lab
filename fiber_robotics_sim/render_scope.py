"""Generate expensive views only for the selected tracked tab.

Controls and model calculations still run, retaining widget state and the shared
experiment reports. Context-local state keeps concurrent sessions independent.
"""
from contextvars import ContextVar

_VISIBLE = ContextVar("fiber_view_visible", default=True)


def visible():
    return _VISIBLE.get()


class ViewTab:
    def __init__(self, tab, active):
        self.tab = tab
        self.active = active

    def __enter__(self):
        self.token = _VISIBLE.set(self.active)
        return self.tab.__enter__()

    def __exit__(self, *exc):
        try:
            return self.tab.__exit__(*exc)
        finally:
            _VISIBLE.reset(self.token)


def tracked_views(tabs):
    parent_active = visible()
    return tuple(ViewTab(tab, parent_active and tab.open) for tab in tabs)
