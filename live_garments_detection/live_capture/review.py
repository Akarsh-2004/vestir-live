"""Post-capture review screen for selecting processed items."""

from __future__ import annotations

import cv2
import numpy as np

from processor import AsyncProcessor, CapturedItem, ProcessStatus


def _draw_thumbnail_grid(
    canvas: np.ndarray,
    items: list[CapturedItem],
    selected_idx: int,
    thumb_size: int = 140,
    cols: int = 4,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    margin = 20
    start_y = 80

    for i, item in enumerate(items):
        col = i % cols
        row = i // cols
        x = margin + col * (thumb_size + 15)
        y = start_y + row * (thumb_size + 50)

        if y + thumb_size > h - 60:
            break

        thumb = cv2.resize(item.crop, (thumb_size, thumb_size))
        border_color = (0, 200, 100) if i == selected_idx else (80, 80, 80)
        if not item.selected:
            border_color = (60, 60, 60)
            thumb = (thumb * 0.5).astype(np.uint8)

        cv2.rectangle(canvas, (x - 2, y - 2), (x + thumb_size + 2, y + thumb_size + 2), border_color, 3)
        canvas[y : y + thumb_size, x : x + thumb_size] = thumb

        status = item.status.value
        if item.status == ProcessStatus.DONE and item.attributes:
            label = f"{item.attributes.get('category', '?')} / {item.attributes.get('primaryColor', '?')}"
        elif item.status == ProcessStatus.PROCESSING:
            label = "Processing..."
        elif item.status == ProcessStatus.FAILED:
            label = "Failed"
        else:
            label = status

        check = "[x]" if item.selected else "[ ]"
        cv2.putText(canvas, f"{check} {label[:22]}", (x, y + thumb_size + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)

    return canvas


def run_review(processor: AsyncProcessor, window_name: str = "Review Captured Items") -> list[CapturedItem]:
    items: list[CapturedItem] = []
    selected_idx = 0

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 900, 700)

    while True:
        items = processor.get_items()
        if not items:
            canvas = np.zeros((500, 800, 3), dtype=np.uint8)
            cv2.putText(canvas, "No items captured.", (200, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2, cv2.LINE_AA)
        else:
            selected_idx = min(selected_idx, len(items) - 1)
            canvas = np.zeros((700, 900, 3), dtype=np.uint8)
            canvas[:] = (30, 30, 35)

            pending = processor.pending_count
            done = processor.done_count
            selected_count = sum(1 for i in items if i.selected)

            cv2.putText(canvas, f"Review: {len(items)} captured | {done} processed | {pending} pending",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "Click thumbnail to toggle | Enter=confirm | Q=quit without saving",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

            _draw_thumbnail_grid(canvas, items, selected_idx)

            if items:
                detail_y = min(80 + ((len(items) - 1) // 4 + 1) * 190, 480)
                item = items[selected_idx]
                cv2.putText(canvas, f"Track #{item.track_id} | conf={item.confidence:.2f} | blur={item.blur_score:.0f}",
                            (20, detail_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
                if item.attributes:
                    attrs = ", ".join(f"{k}: {v}" for k, v in item.attributes.items() if k != "detectionClass")
                    cv2.putText(canvas, attrs[:85], (20, detail_y + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 200), 1, cv2.LINE_AA)

            cv2.putText(canvas, f"Selected: {selected_count} items to add",
                        (20, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 220, 150), 2, cv2.LINE_AA)

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(100) & 0xFF

        if key == ord("q"):
            break
        if key == 13 or key == 10:  # Enter
            break
        if key == ord(" ") and items:
            items[selected_idx].selected = not items[selected_idx].selected
        if key == 83 or key == ord("d"):  # right arrow or d
            selected_idx = min(selected_idx + 1, len(items) - 1) if items else 0
        if key == 81 or key == ord("a"):  # left arrow or a
            selected_idx = max(selected_idx - 1, 0)

    cv2.destroyWindow(window_name)
    return [i for i in processor.get_items() if i.selected]
