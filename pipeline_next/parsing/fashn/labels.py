"""Label definitions for FASHN Human Parser (fashn-ai/fashn-human-parser)."""

from typing import Dict, List

IDS_TO_LABELS: Dict[int, str] = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}

LABELS_TO_IDS: Dict[str, int] = {v: k for k, v in IDS_TO_LABELS.items()}

FASHN_CLASS_COUNT = len(IDS_TO_LABELS)

# Garment-relevant labels (excludes skin / identity regions used only for cleanup)
GARMENT_LABELS: List[str] = [
    "top",
    "dress",
    "skirt",
    "pants",
    "belt",
    "bag",
    "hat",
    "scarf",
    "glasses",
    "feet",
    "jewelry",
]

IDENTITY_LABELS: List[str] = ["face", "hair", "jewelry", "bag", "glasses", "hat"]
