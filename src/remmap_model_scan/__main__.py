"""Module entry point for python -m remmap_model_scan."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
