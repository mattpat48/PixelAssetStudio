"""CLI and Desktop GUI entry point for PixelAssetStudio."""

from __future__ import annotations

import sys
from typing import List, Optional

import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")

from .ui.app_window import PixelStudioApp


def main(argv: Optional[List[str]] = None) -> int:
    """Launch the PixelAssetStudio GTK 3 desktop application."""
    args = list(sys.argv if argv is None else argv)
    if "--version" in args:
        from . import __version__
        print(f"PixelAssetStudio {__version__}")
        return 0
    app = PixelStudioApp()
    return int(app.run(args))


if __name__ == "__main__":
    sys.exit(main())
