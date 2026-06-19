"""Vestir Live Capture — vision-only CLI (YOLO + track + GrabCut, no server)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline_next.live_scan.vision_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
