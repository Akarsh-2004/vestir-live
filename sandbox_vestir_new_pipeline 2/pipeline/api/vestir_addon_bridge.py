"""
Expose pipeline_next vestir-addon routes when the sandbox backend (pipeline.main) is used.
Run the canonical backend with: uvicorn pipeline_next.main:app --port 8011
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline_next.api.vestir_addon import router  # noqa: E402

__all__ = ["router"]
