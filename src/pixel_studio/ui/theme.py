"""Dark pixel-art editor GTK 3 CSS styling."""

from __future__ import annotations

import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, Gtk


_DARK_PIXEL_CSS = b"""
window, .background {
    background-color: #1c1924;
    color: #ece6f5;
}
headerbar {
    background-image: none;
    background-color: #15121c;
    color: #ece6f5;
    border-bottom: 1px solid #332c42;
}
stacksidebar list {
    background-color: #17141f;
    color: #ece6f5;
    border-right: 1px solid #332c42;
}
stacksidebar row {
    padding: 10px 14px;
}
stacksidebar row:selected {
    background-color: #4b367c;
    color: #ffffff;
}
.panel-box {
    background-color: #221e2b;
    border: 1px solid #352f44;
    border-radius: 4px;
    padding: 8px;
}
.section-title {
    font-weight: bold;
    color: #ff99c2;
}
.seamless-badge-ok {
    background-color: #1c5e48;
    color: #94f2d7;
    font-weight: bold;
    border-radius: 4px;
    padding: 3px 8px;
}
.seamless-badge-warn {
    background-color: #6b4c1b;
    color: #ffe066;
    font-weight: bold;
    border-radius: 4px;
    padding: 3px 8px;
}
.status-bar {
    background-color: #14111a;
    border-top: 1px solid #332c42;
    padding: 4px 10px;
}
"""


def apply_dark_theme() -> None:
    """Apply dark theme preference and custom CSS to the default Gdk Screen."""
    settings = Gtk.Settings.get_default()
    if settings is not None:
        try:
            settings.set_property("gtk-application-prefer-dark-theme", True)
        except Exception:
            pass

    screen = Gdk.Screen.get_default()
    if screen is not None:
        provider = Gtk.CssProvider()
        try:
            provider.load_from_data(_DARK_PIXEL_CSS)
            Gtk.StyleContext.add_provider_for_screen(
                screen,
                provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )
        except Exception:
            pass
