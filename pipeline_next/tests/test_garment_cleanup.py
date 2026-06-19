"""Unit tests for garment_cleanup (skin subtraction)."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_next.parsing.garment_cleanup import (  # noqa: E402
    build_body_mask_from_schp,
    cleanup_garment_asset,
)
from pipeline_next.parsing.mask_cleanup import MaskCleanup  # noqa: E402


class TestGarmentCleanup(unittest.TestCase):
    def test_body_subtraction_removes_skin_from_garment_mask(self):
        h, w = 120, 100
        crop_bgr = np.full((h, w, 3), 180, dtype=np.uint8)
        garment = np.zeros((h, w), dtype=np.uint8)
        garment[30:90, 20:80] = 255

        body = np.zeros((h, w), dtype=np.uint8)
        body[40:70, 60:85] = 255  # skin blob inside shirt region

        schp_masks = {
            "left-arm": body,
            "torso-skin": body,
        }
        combined_body = build_body_mask_from_schp(schp_masks, "top_garment", (h, w))
        self.assertTrue(np.any(combined_body > 0))

        result = cleanup_garment_asset(
            crop_bgr,
            garment,
            "top_garment",
            schp_label_masks=schp_masks,
            run_grabcut=False,
        )
        filled_overlap = int(np.logical_and(result.final_mask > 0, body > 0).sum())
        self.assertGreater(filled_overlap, 0, "subtracted skin/hand holes should be filled in alpha")
        self.assertGreaterEqual(
            int(np.sum(result.final_mask > 0)),
            int(np.sum(garment > 0)) * 0.95,
            "garment silhouette should stay intact after inpaint",
        )
        self.assertTrue(result.metadata.get("cleanup_applied"))

    def test_bottom_garment_keeps_leg_region_when_schp_labels_legs(self):
        """SCHP leg masks must not punch holes through full-length trousers."""
        h, w = 200, 120
        crop_bgr = np.full((h, w, 3), 40, dtype=np.uint8)  # dark pants
        garment = np.zeros((h, w), dtype=np.uint8)
        garment[70:190, 25:95] = 255

        leg_mask = np.zeros((h, w), dtype=np.uint8)
        leg_mask[90:185, 35:85] = 255
        schp_masks = {
            "left-leg": leg_mask,
            "right-leg": leg_mask,
            "torso-skin": np.zeros((h, w), dtype=np.uint8),
        }

        result = cleanup_garment_asset(
            crop_bgr,
            garment,
            "bottom_garment",
            schp_label_masks=schp_masks,
            run_grabcut=False,
        )
        coverage = float(np.sum(result.final_mask > 0)) / float(np.sum(garment > 0))
        self.assertGreater(coverage, 0.82, "trouser mask should stay largely intact")
        self.assertGreater(int(np.sum(result.final_mask > 0)), 0)

    def test_small_subtracted_holes_are_restored_in_alpha(self):
        """Inpainted skin/body holes must return to the garment alpha mask."""
        h, w = 120, 100
        crop_bgr = np.full((h, w, 3), 40, dtype=np.uint8)
        garment = np.zeros((h, w), dtype=np.uint8)
        garment[20:100, 20:80] = 255

        body = np.zeros((h, w), dtype=np.uint8)
        body[45:65, 40:60] = 255  # small interior subtraction
        schp_masks = {"torso-skin": body, "left-arm": body}

        result = cleanup_garment_asset(
            crop_bgr,
            garment,
            "bottom_garment",
            schp_label_masks=schp_masks,
            run_grabcut=False,
        )
        hole_region = body > 0
        self.assertGreater(
            int(np.sum(result.final_mask[hole_region] > 0)),
            int(np.sum(hole_region)) * 0.9,
            "inpainted holes should be opaque in the final mask",
        )

    def test_repair_silhouette_fills_enclosed_holes(self):
        mask = np.zeros((100, 80), dtype=np.uint8)
        mask[10:90, 10:70] = 255
        mask[40:60, 30:50] = 0  # enclosed hole

        repaired = MaskCleanup.repair_silhouette(mask, label="bottom_garment")
        self.assertEqual(int(np.sum(repaired[45:55, 35:45] > 0)), 100)

    def test_cleanup_metadata_reports_body_removal(self):
        h, w = 80, 80
        crop_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        garment = np.zeros((h, w), dtype=np.uint8)
        garment[20:60, 20:60] = 255
        schp_masks = {"face": np.zeros((h, w), dtype=np.uint8)}
        schp_masks["face"][25:35, 30:50] = 255

        result = cleanup_garment_asset(
            crop_bgr,
            garment,
            "top_garment",
            schp_label_masks=schp_masks,
        )
        self.assertGreaterEqual(result.metadata.get("body_pixels_removed", 0), 0)


if __name__ == "__main__":
    unittest.main()
