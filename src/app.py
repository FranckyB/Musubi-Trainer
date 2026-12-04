"""Starts the browser app.

The desktop window is gone. ``python -m src.app`` opens the same local page as
``python -m src.web --open``.
"""
from __future__ import annotations

import sys

from .web.server import main


if __name__ == "__main__":
    argv = [arg for arg in sys.argv[1:] if arg.startswith("-")]
    if "--open" not in argv:
        argv.append("--open")
    raise SystemExit(main(argv))
