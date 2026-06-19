"""Expose pipeline_next billing routes on the sandbox backend."""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline_next.api.billing import router  # noqa: E402

__all__ = ["router"]
