"""Lightweight dark pixel-art studio GTK 3 CSS theme (zero heavy shadows or animations)."""

from __future__ import annotations

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gtk  # noqa: E402

_STUDIO_CSS = b"""
window, .studio-window {
    background-color: #151821;
    color: #e6eaf4;
}

.studio-header {
    background-color: #1b1f2b;
    border-bottom: 1px solid #2b3143;
    padding: 8px 12px;
}

.studio-title {
    font-size: 14px;
    font-weight: 700;
    color: #f3f5fc;
}

.studio-subtitle {
    font-size: 11px;
    color: #939db5;
}

.studio-card {
    background-color: #1c202c;
    border: 1px solid #2c3346;
    border-radius: 8px;
    padding: 10px 12px;
}

.card-title {
    font-size: 11px;
    font-weight: 700;
    color: #9ba7c2;
    letter-spacing: 0.4px;
}

.muted-label {
    color: #949fb8;
    font-size: 11px;
}

.status-pill {
    background-color: #232838;
    border: 1px solid #323a50;
    border-radius: 6px;
    padding: 4px 8px;
    color: #cfd6e8;
    font-size: 11px;
}

.preview-well {
    background-color: #11141c;
    border: 1px solid #2f374b;
    border-radius: 6px;
    padding: 4px;
}

label {
    color: #dce2f0;
}

entry, spinbutton {
    background-color: #13161f;
    color: #eff2fa;
    border: 1px solid #333b52;
    border-radius: 5px;
    padding: 5px 8px;
    caret-color: #7c8cff;
}

entry:focus, spinbutton:focus {
    border-color: #6c7bff;
}

button {
    background-image: none;
    background-color: #252b3b;
    color: #e6eaf4;
    border: 1px solid #374059;
    border-radius: 6px;
    padding: 5px 10px;
}

button:hover {
    background-color: #2f374c;
    border-color: #4b5675;
}

button:active {
    background-color: #1e2331;
}

button:disabled {
    background-color: #1a1e28;
    color: #5f6880;
    border-color: #252b3a;
}

button.primary-action {
    background-color: #5a67f2;
    border-color: #7380ff;
    color: #ffffff;
    font-weight: 700;
}

button.primary-action:hover {
    background-color: #6b77ff;
    border-color: #8c96ff;
}

button.primary-action:disabled {
    background-color: #2a2f46;
    border-color: #353b56;
    color: #767f99;
}

button.accent-action {
    background-color: #1f6f5c;
    border-color: #2e997f;
    color: #f0fffb;
    font-weight: 600;
}

button.accent-action:hover {
    background-color: #27856f;
    border-color: #3db89a;
}

button.accent-action:disabled {
    background-color: #1a2826;
    border-color: #253835;
    color: #5e7873;
}

button.danger-action {
    background-color: #6b2936;
    border-color: #913a4b;
    color: #ffecef;
}

button.danger-action:hover {
    background-color: #823242;
}

button.chip-active {
    background-color: #4954c7;
    border-color: #7d88ff;
    color: #ffffff;
    font-weight: 700;
}

button.tab-btn {
    background-color: #212635;
    border: 1px solid #30384e;
    border-radius: 6px;
    padding: 5px 14px;
    font-weight: 600;
}

button.tab-btn.tab-active {
    background-color: #5a67f2;
    border-color: #7d88ff;
    color: #ffffff;
}

combobox button.combo {
    background-color: #1b202d;
    border: 1px solid #333b52;
    color: #e6eaf4;
}

checkbutton {
    color: #d6dceb;
}

progressbar trough {
    background-color: #13161f;
    border: 1px solid #2e3549;
    border-radius: 5px;
    min-height: 16px;
}

progressbar progress {
    background-color: #5a67f2;
    border-radius: 4px;
}

separator {
    background-color: #2a3042;
    min-height: 1px;
}

scrolledwindow {
    background-color: #11141c;
    border: 1px solid #2d3447;
    border-radius: 6px;
}
"""

_APPLIED = False


def apply_studio_theme() -> None:
    """Install the dark PixelUI-64 studio CSS theme once per display screen."""
    global _APPLIED
    if _APPLIED:
        return
    screen = Gdk.Screen.get_default()
    if screen is None:
        return
    provider = Gtk.CssProvider()
    provider.load_from_data(_STUDIO_CSS)
    Gtk.StyleContext.add_provider_for_screen(
        screen,
        provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )
    _APPLIED = True
