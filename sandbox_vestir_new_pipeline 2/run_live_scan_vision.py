"""Launch live scan vision-only CLI (no server, no Gemini)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_next.live_scan.vision_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
