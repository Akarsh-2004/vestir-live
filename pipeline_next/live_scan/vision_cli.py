"""Standalone OpenCV live scan — vision only (YOLO + track + quality + GrabCut).

No FastAPI, auth, Gemini, or FASHN. Click a bbox to save a crop under
data/storage/debug/live_scan_vision/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
from pipeline_next.live_scan.capture_processor import preview_capture_attributes
from pipeline_next.live_scan.session import LiveScanSession
from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop

logger = logging.getLogger("VestirAI.LiveScanVisionCLI")

# Shared state for mouse callback
_click_state: dict = {}


def _default_output_dir() -> Path:
    out = settings.storage_dir / "debug" / "live_scan_vision"
    out.mkdir(parents=True, exist_ok=True)
    return out


def open_camera(index: int) -> cv2.VideoCapture:
    """Open webcam — DirectShow first on Windows (MSMF often fails if cam is busy)."""
    backends: list[int | None] = []
    if sys.platform == "win32":
        backends.extend([cv2.CAP_DSHOW, cv2.CAP_MSMF, None])
    else:
        backends.append(None)

    last_err = ""
    for backend in backends:
        try:
            cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ok, _ = cap.read()
                if ok:
                    return cap
                cap.release()
                last_err = f"index {index} opened but read() failed (backend={backend})"
            else:
                last_err = f"index {index} not opened (backend={backend})"
        except Exception as exc:
            last_err = str(exc)

    raise RuntimeError(
        f"Unable to access webcam: {last_err}. "
        "Close other apps using the camera (browser live scan, Zoom, etc.) and retry, "
        "or pass --video path/to/file.mp4"
    )


def open_video_source(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path}")
    return cap


def _grabcut_rgba(img_bgr: np.ndarray, box: list[int], polygon: list | None = None) -> np.ndarray | None:
    from pipeline_next.live_scan.sam_crop import extract_sam_garment_rgba

    rgba = extract_sam_garment_rgba(img_bgr, [float(v) for v in box], polygon)
    if rgba is not None:
        return rgba
    h, w = img_bgr.shape[:2]
    poly = polygon or [[0, 0], [w, 0], [w, h], [0, h]]
    try:
        mask = sam2_segmenter.refine_mask_from_polygon(img_bgr, poly)
        rgba = sam2_segmenter.extract_transparent_crop(img_bgr, mask, box)
        return cleanup_rgba_crop(rgba, label="top_garment")
    except Exception as exc:
        logger.warning("GrabCut failed: %s", exc)
        return None


def _bbox_color(quality_score: float) -> tuple[int, int, int]:
    if quality_score >= 0.7:
        return (100, 220, 100)   # green BGR
    if quality_score >= 0.4:
        return (100, 200, 255)   # amber
    return (180, 180, 180)       # grey


def _hit_detection(detections: list, x: int, y: int) -> dict | None:
    best: dict | None = None
    best_area = float("inf")
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best = det
                best_area = area
    return best


def _on_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
    if event == cv2.EVENT_LBUTTONDOWN:
        _click_state["x"] = x
        _click_state["y"] = y
        _click_state["clicked"] = True


def _save_detection(
    session: LiveScanSession,
    det: dict,
    out: Path,
    *,
    save_cutouts: bool,
) -> int:
    track_id = det["track_id"]
    box = det["box"]
    frame = session.get_track_frame(track_id)
    if frame is None:
        frame = session.full_frame
    if frame is None:
        print(f"  skip #{track_id}: no frame stored")
        return 0

    crop = session.extract_crop(box)
    jpg_path = out / f"track_{track_id}.jpg"
    cv2.imwrite(str(jpg_path), crop)
    attrs = preview_capture_attributes(
        crop,
        class_name=det.get("class_name", "garment"),
        confidence=float(det.get("confidence", 0.5)),
    )
    print(
        f"  saved #{track_id}: {attrs.get('category')} / {attrs.get('primaryColor')} "
        f"-> {jpg_path.name}"
    )
    if save_cutouts:
        poly = det.get("polygon")
        rgba = _grabcut_rgba(frame, box, poly)
        if rgba is not None:
            png_path = out / f"track_{track_id}.png"
            cv2.imwrite(str(png_path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return 1


def run_vision_cli(
    *,
    camera_index: int = 0,
    video_path: str | None = None,
    output_dir: Path | None = None,
    save_cutouts: bool = True,
) -> int:
    out = output_dir or _default_output_dir()
    session = LiveScanSession(job_id="vision_local")

    if video_path:
        camera = open_video_source(video_path)
    else:
        camera = open_camera(camera_index)

    window = "Vestir Live Scan (vision only)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, _on_mouse)

    print(f"Vision-only mode — outputs: {out}")
    print("Click a bbox to save. D = done, Q = quit.")
    done = False
    saved = 0
    saved_tracks: set[int] = set()
    read_failures = 0
    latest_detections: list = []

    while not done:
        success, frame = camera.read()
        if not success:
            read_failures += 1
            if video_path or read_failures >= 30:
                break
            cv2.waitKey(50)
            continue
        read_failures = 0

        result = session.process_frame(frame)
        latest_detections = list(result.get("detections") or [])
        display = frame.copy()

        for det in latest_detections:
            x1, y1, x2, y2 = det["box"]
            qs = float(det.get("quality_score", det.get("confidence", 0.5)))
            color = _bbox_color(qs)
            thickness = 2 if qs >= 0.4 else 1
            cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
            if qs >= 0.4:
                label = f"#{det['track_id']} {det.get('class_name', 'garment')}"
                cv2.putText(
                    display, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
                )
            if det["track_id"] in saved_tracks:
                cv2.putText(
                    display, "saved", (x1, y2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1, cv2.LINE_AA,
                )

        # Mouse click → save hit detection
        if _click_state.pop("clicked", False):
            hit = _hit_detection(latest_detections, _click_state["x"], _click_state["y"])
            if hit and hit["track_id"] not in saved_tracks:
                saved += _save_detection(session, hit, out, save_cutouts=save_cutouts)
                saved_tracks.add(hit["track_id"])
            elif not hit:
                print("  click missed all bboxes")

        cv2.putText(
            display,
            f"VISION | saved: {saved} | dets: {len(latest_detections)} | "
            f"mode: {result.get('detection_mode', '?')}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("d")):
            done = True

    camera.release()
    cv2.destroyWindow(window)
    print(f"\nDone. {saved} capture(s) in {out}")
    return saved


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Live wardrobe scan — vision pipeline only")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--video", type=str, default="", help="Use video file instead of webcam")
    parser.add_argument("--output", type=str, default="", help="Output directory")
    parser.add_argument("--no-cutouts", action="store_true", help="Skip GrabCut PNG export")
    args = parser.parse_args()
    out = Path(args.output) if args.output else None
    run_vision_cli(
        camera_index=args.camera,
        video_path=args.video or None,
        output_dir=out,
        save_cutouts=not args.no_cutouts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
