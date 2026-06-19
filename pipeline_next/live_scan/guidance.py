"""Map quality reasons to user-facing scan guidance."""

from __future__ import annotations

# Priority order — first matching reason wins for primary hint.
_REASON_PRIORITY: tuple[str, ...] = (
    "edge_cutoff",
    "too_small",
    "incomplete",
    "occluded",
    "blurry",
    "motion_blur",
    "low_lighting",
    "low_confidence",
    "low_mask_quality",
    "cluttered_background",
)

REASON_HINTS: dict[str, str] = {
    "edge_cutoff": "Center the garment in frame",
    "too_small": "Move closer",
    "incomplete": "Entire garment not visible",
    "occluded": "Uncover the garment",
    "blurry": "Hold still — image is blurry",
    "motion_blur": "Hold still",
    "low_lighting": "Reduce glare or add light",
    "low_confidence": "Point camera at clothing",
    "low_mask_quality": "Adjust angle for a clearer view",
    "cluttered_background": "Reduce background clutter",
}

READY_HINT = "Ready — tap to identify"


def primary_guidance(reasons: list[str], *, ready: bool = False) -> str:
    """Return the highest-priority guidance string for the client overlay."""
    if ready and not reasons:
        return READY_HINT
    for key in _REASON_PRIORITY:
        if key in reasons:
            return REASON_HINTS.get(key, "Adjust camera position")
    if ready:
        return READY_HINT
    return ""
