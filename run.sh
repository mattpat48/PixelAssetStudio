#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 -c "
import sys
missing = []
for mod in ('gi', 'cairo', 'PIL', 'numpy', 'scipy'):
    try:
        __import__(mod)
    except ImportError:
        missing.append(mod)
if missing:
    sys.stderr.write(f'Missing required Python modules: {missing}\n')
    sys.exit(1)
import gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk
"

export PYTHONPATH="${SCRIPT_DIR}/src:${PYTHONPATH:-}"
exec python3 -m pixel_studio.main "$@"
