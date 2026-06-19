import cv2
import numpy as np
from typing import List, Tuple
from pipeline_next.config import settings

class MaskCleanup:
    """
    Cleans up raw semantic segmentations using advanced mathematical morphology,
    connected component analysis, hole filling, and contour smoothing/simplification.
    """

    @classmethod
    def fill_holes(cls, mask: np.ndarray) -> np.ndarray:
        """
        Fill fully enclosed background regions using flood-fill from the image border.
        """
        if mask is None or mask.size == 0 or not np.any(mask > 0):
            return mask.copy() if mask is not None else mask

        fg = ((mask > 0).astype(np.uint8) * 255)
        h, w = fg.shape
        inv = cv2.bitwise_not(fg)
        flood = inv.copy()
        flood_pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_pad, (0, 0), 0)
        return cv2.bitwise_or(fg, flood)

    @classmethod
    def repair_silhouette(cls, mask: np.ndarray, label: str = "top_garment") -> np.ndarray:
        """Bridge small parser gaps, then fill enclosed holes without eroding silhouettes."""
        if mask is None or not np.any(mask > 0):
            return mask.copy() if mask is not None else mask

        ys, xs = np.where(mask > 0)
        bbox_w = max(1, int(xs.max() - xs.min() + 1))
        bbox_h = max(1, int(ys.max() - ys.min() + 1))

        if label == "bottom_garment":
            out = cls.bridge_bottom_garment_mask(mask)
            k_w = max(9, int(bbox_w * 0.06)) | 1
            k_h = max(7, int(bbox_h * 0.04)) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w, k_h))
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)
            return cls.fill_holes(out)

        if label in {"top_garment", "outerwear"}:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            return cls.fill_holes(closed)

        k = max(5, int(min(bbox_w, bbox_h) * 0.03)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return cls.fill_holes(closed)

    @classmethod
    def bridge_bottom_garment_mask(cls, mask: np.ndarray) -> np.ndarray:
        """Merge disconnected left/right pant legs into one review silhouette."""
        if mask is None or not np.any(mask > 0):
            return mask.copy() if mask is not None else mask

        from pipeline_next.parsing.occlusion_repair import component_filter

        out = ((mask > 0).astype(np.uint8) * 255).copy()
        ys, xs = np.where(out > 0)
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        bbox_w = max(1, x2 - x1 + 1)
        bbox_h = max(1, y2 - y1 + 1)

        row_filled = np.zeros_like(out)
        min_row = max(3, int(bbox_w * 0.04))
        for y in range(y1, y2 + 1):
            row_xs = np.where(out[y] > 0)[0]
            if len(row_xs) < min_row:
                continue
            row_filled[y, int(row_xs.min()) : int(row_xs.max()) + 1] = 255
        out = cv2.bitwise_or(out, row_filled)

        col_active = np.any(out > 0, axis=0)
        if np.any(col_active):
            cx1 = int(np.where(col_active)[0].min())
            cx2 = int(np.where(col_active)[0].max())
            waist_end = y1 + max(3, int(bbox_h * 0.20))
            out[y1 : waist_end + 1, cx1 : cx2 + 1] = 255

        k_w = max(15, int(bbox_w * 0.40)) | 1
        k_h = max(5, int(bbox_h * 0.06)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)
        out = cls.fill_holes(out)

        min_area = max(120, int(out.size * 0.002))
        out, _ = component_filter(out, min_area=min_area, max_components=1)
        return cls.fill_holes(out)

    @classmethod
    def apply_morphology(cls, mask: np.ndarray, kernel_size: int = None) -> np.ndarray:
        """
        Applies morphological Opening (removes noise) and Closing (bridges gaps).
        Uses a circular structuring element to preserve natural garment curves.
        """
        if kernel_size is None:
            kernel_size = settings.mask_smoothing_kernel
            
        if kernel_size <= 0:
            return mask.copy()
            
        # Ensure odd kernel size
        ksize = kernel_size | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        
        # Opening removes isolated stray noise pixels
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Closing bridges small internal gaps/disconnected threads
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed

    @classmethod
    def filter_connected_components(
        cls,
        mask: np.ndarray,
        min_area: int = None,
        max_components: int = None
    ) -> np.ndarray:
        """
        Runs connected component analysis to remove tiny isolated noise regions and
        optionally isolate the largest contiguous components.
        """
        if min_area is None:
            min_area = settings.min_component_area
            
        if not np.any(mask > 0):
            return mask.copy()
            
        # Run connected components with statistics
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        cleaned = np.zeros_like(mask)
        
        # Background is label 0, start from 1
        components = []
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= min_area:
                components.append((int(area), label))

        components.sort(reverse=True)
        if max_components is not None:
            components = components[:max_components]

        for _, label in components:
            cleaned[labels == label] = 255
                
        return cleaned

    @classmethod
    def smooth_and_simplify(
        cls,
        mask: np.ndarray,
        factor: float = 0.002,
        max_components: int = 1
    ) -> Tuple[np.ndarray, List[List[float]], List[float]]:
        """
        Smooths binary mask contours and simplifies them using the Ramer-Douglas-Peucker (RDP) algorithm.
        Returns the refined binary mask, simplified polygon coordinates, and bounding box [x1, y1, x2, y2].
        """
        h, w = mask.shape[:2]
        refined_mask = np.zeros_like(mask)
        
        if not np.any(mask > 0):
            return refined_mask, [], [0.0, 0.0, 0.0, 0.0]
            
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return refined_mask, [], [0.0, 0.0, 0.0, 0.0]
            
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= settings.min_component_area]
        if not valid_contours:
            return refined_mask, [], [0.0, 0.0, 0.0, 0.0]

        valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:max_components]
        largest_cnt = valid_contours[0]
            
        # 1. Bounding box coordinates
        xs = []
        ys = []
        x2s = []
        y2s = []
        for cnt in valid_contours:
            x, y, gw, gh = cv2.boundingRect(cnt)
            xs.append(x)
            ys.append(y)
            x2s.append(x + gw)
            y2s.append(y + gh)
        bbox = [float(min(xs)), float(min(ys)), float(max(x2s)), float(max(y2s))]
        
        # 2. Polygon simplification (RDP)
        epsilon = factor * cv2.arcLength(largest_cnt, True)
        approx = cv2.approxPolyDP(largest_cnt, epsilon, True)
        polygon = approx.reshape((-1, 2)).astype(float).tolist()
        
        # 3. Redraw smoothed, simplified mask
        cv2.drawContours(refined_mask, [approx], -1, 255, -1)
        for cnt in valid_contours[1:]:
            epsilon_i = factor * cv2.arcLength(cnt, True)
            approx_i = cv2.approxPolyDP(cnt, epsilon_i, True)
            cv2.drawContours(refined_mask, [approx_i], -1, 255, -1)
        
        return refined_mask, polygon, bbox

    @classmethod
    def clean_mask(
        cls,
        mask: np.ndarray,
        *,
        fill_holes: bool = True,
        allowed_mask: np.ndarray = None,
        blocked_mask: np.ndarray = None,
        preserve_components: int = 1,
        min_area: int = None
    ) -> Tuple[np.ndarray, List[List[float]], List[float]]:
        """
        Orchestrates full mask cleanup: hole filling, morphology, size filtering,
        and contour simplification.
        
        Returns:
          - clean_mask: np.ndarray (H, W) cleaned binary mask
          - polygon: List[List[float]] simplified boundary coordinates
          - bbox: List[float] bounding box [x1, y1, x2, y2]
        """
        constrained = mask.copy()
        if allowed_mask is not None:
            constrained = cv2.bitwise_and(constrained, (allowed_mask > 0).astype(np.uint8) * 255)
        if blocked_mask is not None:
            constrained[blocked_mask > 0] = 0

        # Step 1: Fill internal holes when the caller allows it
        step1 = cls.fill_holes(constrained) if fill_holes else constrained
        
        # Step 2: Smooth boundaries via circular opening/closing morphology
        step2 = cls.apply_morphology(step1)
        
        # Step 3: Remove tiny disconnected components
        step3 = cls.filter_connected_components(step2, min_area=min_area, max_components=preserve_components)

        if allowed_mask is not None:
            step3 = cv2.bitwise_and(step3, (allowed_mask > 0).astype(np.uint8) * 255)
        if blocked_mask is not None:
            step3[blocked_mask > 0] = 0
        
        # Step 4: Perform RDP contour simplification and extract bbox/polygon
        clean_mask, polygon, bbox = cls.smooth_and_simplify(step3, max_components=preserve_components)
        
        return clean_mask, polygon, bbox
