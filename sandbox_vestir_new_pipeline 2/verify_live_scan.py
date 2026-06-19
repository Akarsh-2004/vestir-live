"""Verify live scan tap-to-save API (no webcam required).

Usage (from repo root):
  python "sandbox_vestir_new_pipeline 2/verify_live_scan.py"
  python "sandbox_vestir_new_pipeline 2/verify_live_scan.py" --with-gemini
  python "sandbox_vestir_new_pipeline 2/verify_live_scan.py" --api http://127.0.0.1:8011
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline_next.config import settings
from pipeline_next.live_scan.guidance import primary_guidance
from pipeline_next.live_scan.scene_filter import filter_garment_candidates
from pipeline_next.live_scan.session import LiveScanSession
from pipeline_next.live_scan.types import Detection


def _synthetic_frame(w: int = 640, h: int = 480) -> np.ndarray:
    frame = np.full((h, w, 3), 235, dtype=np.uint8)
    # Shirt-like region (should be kept)
    cv2.rectangle(frame, (140, 90), (310, 400), (55, 85, 175), -1)
    # Bottle-like region (should be filtered by scene_filter in real YOLO runs)
    cv2.rectangle(frame, (420, 120), (470, 280), (30, 120, 30), -1)
    return frame


def _frame_jpeg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def verify_track_lifecycle() -> None:
    from pipeline_next.live_scan.track_state import TrackLifecycleManager, TrackStatus

    mgr = TrackLifecycleManager(min_stable_frames=3, auto_stable_frames=2)
    mgr.update_seen(1, 1)
    assert mgr.get(1).status == TrackStatus.TRACKING
    assert not mgr.visible_to_ui(1)
    mgr.update_seen(1, 3)
    assert mgr.get(1).status == TrackStatus.STABLE
    assert mgr.visible_to_ui(1)
    mgr.update_ready_streak(1, True)
    mgr.update_ready_streak(1, True)
    assert mgr.should_auto_capture(1, ready=True, motion_still=True, capture_mode="auto")
    print("[ok] track lifecycle stable-before-show + auto-capture gate")


def verify_unit_modules() -> None:
    d_bottle = Detection(0, 420, 120, 470, 280, 0.9, "bottle", 39)
    d_shirt = Detection(0, 140, 90, 310, 400, 0.88, "shirt", 15)
    kept = filter_garment_candidates([d_bottle, d_shirt])
    assert len(kept) == 1 and kept[0].class_name == "shirt", "scene_filter failed"
    print("[ok] scene_filter keeps garments, rejects bottle")

    session = LiveScanSession(job_id="unit_test")
    frame = _synthetic_frame()
    dets: list = []
    for _ in range(12):
        result = session.process_frame(frame)
        dets = result.get("detections") or []
    print(f"[ok] session processed frames: {len(dets)} stable detection(s)")
    if dets:
        d0 = dets[0]
        assert "quality_score" in d0
        assert "guidance_hint" in d0
        assert "ready_to_capture" in d0
        assert "track_status" in d0
        assert d0.get("polygon") is None, "production should omit polygons"
        print(
            f"     track={d0['track_id']} status={d0['track_status']} "
            f"quality={d0['quality_score']} ready={d0['ready_to_capture']}"
        )
    hint = primary_guidance(["too_small"])
    assert hint == "Move closer"
    print(f"[ok] guidance mapping: too_small -> {hint!r}")


def verify_api(base_url: str, *, with_gemini: bool) -> None:
    base = base_url.rstrip("/")
    health = requests.get(f"{base}/health", timeout=10)
    health.raise_for_status()
    print(f"[ok] backend health: {health.json()}")

    start = requests.post(
        f"{base}/api/vestir-addon/live-scan/start",
        data={"wardrobe_id": "main", "vision_only": "false" if with_gemini else "true"},
        timeout=30,
    )
    start.raise_for_status()
    job_id = start.json()["job_id"]
    print(f"[ok] live-scan started job_id={job_id}")

    frame = _synthetic_frame()
    best_dets: list[dict] = []
    for i in range(9):
        files = {"file": ("frame.jpg", io.BytesIO(_frame_jpeg(frame)), "image/jpeg")}
        resp = requests.post(
            f"{base}/api/vestir-addon/live-scan/{job_id}/frame",
            files=files,
            timeout=120,
        )
        resp.raise_for_status()
        payload = resp.json()
        dets = payload.get("detections") or []
        if dets:
            best_dets = dets
        print(f"     frame {i + 1}: {len(dets)} detection(s)")

    if not best_dets:
        print("[warn] YOLO found no garments on synthetic frame — API wiring OK, try real clothes in UI")
        return

    det = max(best_dets, key=lambda d: d.get("quality_score", 0))
    track_id = det["track_id"]
    box = det["box"]
    print(
        f"[ok] picked track {track_id} quality={det.get('quality_score')} "
        f"hint={det.get('guidance_hint')!r}"
    )

    select = requests.post(
        f"{base}/api/vestir-addon/live-scan/{job_id}/select",
        json={"track_id": track_id, "box": box},
        timeout=180,
    )
    select.raise_for_status()
    sel = select.json()
    print(
        f"[ok] select: {sel.get('color')} {sel.get('category')} "
        f"source={sel.get('metadata_source')}"
    )

    if with_gemini and settings.gemini_api_key:
        assert sel.get("metadata_source") in ("gemini", "offline", "vision_only"), sel
    print("[ok] full tap-to-select API path verified")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Vestir live scan pipeline")
    parser.add_argument("--api", default="", help="If set, hit HTTP API at this base URL")
    parser.add_argument("--with-gemini", action="store_true", help="API test without vision_only")
    parser.add_argument("--unit-only", action="store_true", help="Skip API calls")
    args = parser.parse_args()

    verify_track_lifecycle()
    verify_unit_modules()

    if args.unit_only:
        return 0

    api_base = args.api or "http://127.0.0.1:8011"
    try:
        verify_api(api_base, with_gemini=args.with_gemini)
    except requests.exceptions.ConnectionError:
        print(
            "\n[skip] API test — backend not running.\n"
            "  Start: .\\start_live_scan_dev.ps1\n"
            "  Then:  python \"sandbox_vestir_new_pipeline 2/verify_live_scan.py\" --with-gemini"
        )
        return 0
    except requests.HTTPError as exc:
        print(f"[fail] API error: {exc.response.status_code} {exc.response.text[:300]}")
        return 1

    print("\nManual UI test:")
    print("  1. .\\start_live_scan_dev.ps1")
    print('  2. cd "sandbox_vestir_new_pipeline 2\\frontend"; npm run dev')
    print("  3. http://localhost:5188 -> + -> Live scan")
    print("  4. Pan slowly across clothes — items appear in the filmstrip automatically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
