"""Interactive bottom Palette Bar widget showing all active palette swatches and RGB/HEX readout."""

from __future__ import annotations

from typing import Callable, Optional, Tuple
import cairo
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, Gtk

from ..core.color_space import rgb_to_hex
from ..core.palette import Palette, load_all_palettes


class PaletteBar(Gtk.Box):
    """
    Bottom interactive palette strip showing all color swatches of the active `Palette`.
    Clicking a swatch selects the color, displays its HEX and RGB values, copies HEX to clipboard,
    and invokes `on_color_selected(rgb, hex_str)`.
    """

    def __init__(
        self,
        palette: Optional[Palette] = None,
        on_color_selected: Optional[Callable[[Tuple[int, int, int], str], None]] = None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.get_style_context().add_class("status-bar")

        if palette is None:
            all_pals = load_all_palettes()
            palette = next(iter(all_pals.values()))

        self.palette: Palette = palette
        self.selected_index: int = 0
        self.on_color_selected = on_color_selected

        self.title_label = Gtk.Label(label=f"PALETTE: {self.palette.name}")
        self.pack_start(self.title_label, False, False, 4)

        self.swatch_area = Gtk.DrawingArea()
        self.swatch_area.set_size_request(480, 26)
        self.swatch_area.set_hexpand(True)
        self.swatch_area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
        self.swatch_area.connect("draw", self._on_draw_swatches)
        self.swatch_area.connect("button-press-event", self._on_swatch_clicked)
        self.pack_start(self.swatch_area, True, True, 0)

        self.color_readout = Gtk.Label(label="")
        self.pack_end(self.color_readout, False, False, 6)

        self._update_readout()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.selected_index = min(self.selected_index, max(0, len(palette) - 1))
        self.title_label.set_text(f"PALETTE: {self.palette.name} ({len(self.palette)})")
        self._update_readout()
        self.swatch_area.queue_draw()

    @property
    def selected_color(self) -> Tuple[int, int, int]:
        if not self.palette.colors:
            return (255, 255, 255)
        idx = int( max(0, min(self.selected_index, len(self.palette.colors) - 1)))
        return self.palette.colors[idx]

    def _update_readout(self) -> None:
        c = self.selected_color
        hx = rgb_to_hex(c)
        self.color_readout.set_text(f"{hx}  RGB({c[0]}, {c[1]}, {c[2]})")

    def _on_draw_swatches(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        alloc = widget.get_allocation()
        w = max(1, alloc.width)
        h = max(1, alloc.height)
        n = max(1, len(self.palette.colors))
        sw_w = w / float(n)

        for idx, (r, g, b) in enumerate(self.palette.colors):
            x0 = idx * sw_w
            cr.set_source_rgb(r / 255.0, g / 255.0, b / 255.0)
            cr.rectangle(x0, 2, sw_w - 1, h - 4)
            cr.fill()

            if idx == self.selected_index:
                cr.set_source_rgb(1.0, 1.0, 1.0)
                cr.set_line_width(2.0)
                cr.rectangle(x0 + 1, 2, max(2.0, sw_w - 3), h - 4)
                cr.stroke()

        return False

    def _on_swatch_clicked(self, widget: Gtk.DrawingArea, event: Gdk.EventButton) -> bool:
        alloc = widget.get_allocation()
        w = max(1, alloc.width)
        n = max(1, len(self.palette.colors))
        idx = int((event.x / float(w)) * n)
        idx = max(0, min(n - 1, idx))
        self.selected_index = idx
        self._update_readout()
        self.swatch_area.queue_draw()

        c = self.selected_color
        hx = rgb_to_hex(c)
        display = Gdk.Display.get_default()
        if display is not None:
            clipboard = Gtk.Clipboard.get_default(display)
            if clipboard is not None:
                clipboard.set_text(hx, -1)

        if self.on_color_selected is not None:
            self.on_color_selected(c, hx)
        return True
