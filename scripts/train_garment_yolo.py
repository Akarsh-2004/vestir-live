#!/usr/bin/env python3
"""
Fine-tune YOLO on the Roboflow garment-classifier dataset.

Dataset: garment-classifier.v1i.yolov8.zip or garment-classifier.v1i.yolov11.zip (88 classes, ~13k images)
Output:  data/models/garment-classifier/weights/best.pt

AMD / Ryzen (no NVIDIA CUDA):
  python scripts/train_garment_yolo.py --profile amd-ryzen
  python scripts/train_garment_yolo.py --device dml   # experimental, needs torch-directml

Apple Silicon (M1/M2/M3/M4):
  python scripts/train_garment_yolo.py --profile apple-silicon --epochs 8

Usage (from repo root):
  python scripts/train_garment_yolo.py
  python scripts/train_garment_yolo.py --epochs 10 --device cuda
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_ZIP = REPO / "garment-classifier.v1i.yolov8.zip"
YOLOV11_ZIP = REPO / "garment-classifier.v1i.yolov11.zip"
EXTRACTED_ROOT = REPO / "garment-classifier.v1i.yolov11"
ALT_ZIP = REPO / "data" / "garment-classifier-extracted.zip"
DATASET_DIR = REPO / "data" / "datasets" / "garment-classifier"
OUTPUT_DIR = REPO / "data" / "models" / "garment-classifier"


def dataset_ready(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "data.yaml").is_file()
        and (path / "train" / "images").is_dir()
    )


def find_dataset_zip(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Dataset zip not found: {explicit}")

    for candidate in (YOLOV11_ZIP, DEFAULT_ZIP, ALT_ZIP):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Garment training dataset not found.\n"
        "Provide ONE of:\n"
        f"  1. {YOLOV11_ZIP.name} or {DEFAULT_ZIP.name} in repo root\n"
        f"  2. {EXTRACTED_ROOT.name}/ with data.yaml + train/images/\n"
        f"  3. {ALT_ZIP.relative_to(REPO)} (pre-extracted folder archive)\n"
        f"  4. {DATASET_DIR.relative_to(REPO)}/ with data.yaml + train/images/\n"
        "If you already trained on another machine, copy best.pt to:\n"
        "  data/models/garment-classifier/weights/best.pt"
    )


def _normalize_extracted_root(dest: Path) -> Path:
    """Roboflow zips often add one extra top-level folder."""
    if dataset_ready(dest):
        return dest
    for child in dest.iterdir():
        if child.is_dir() and dataset_ready(child):
            print(f"[ok] using nested dataset root {child}")
            return child
    return dest


def extract_dataset(zip_path: Path, dest: Path) -> Path:
    if dataset_ready(dest):
        print(f"[skip] dataset already extracted at {dest}")
        return dest

    print(f"[extract] {zip_path} -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return _normalize_extracted_root(dest)


def ensure_dataset(*, zip_path: Path | None, dataset_dir: Path) -> Path:
    if dataset_ready(dataset_dir):
        print(f"[skip] dataset already at {dataset_dir}")
        return dataset_dir
    if dataset_ready(EXTRACTED_ROOT):
        print(f"[ok] using pre-extracted dataset at {EXTRACTED_ROOT}")
        return EXTRACTED_ROOT
    resolved_zip = find_dataset_zip(zip_path)
    return extract_dataset(resolved_zip, dataset_dir)


def write_data_yaml(dataset_dir: Path) -> Path:
    """Write data.yaml with absolute paths (Roboflow relative paths break on Windows)."""
    yaml_path = dataset_dir / "data.yaml"
    train = (dataset_dir / "train" / "images").resolve()
    val = (dataset_dir / "valid" / "images").resolve()
    test = (dataset_dir / "test" / "images").resolve()

    nc = 88
    names_line = ""
    if yaml_path.is_file():
        for line in yaml_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("names:"):
                names_line = line
            elif line.startswith("nc:"):
                nc = int(line.split(":", 1)[1].strip())

    content = f"""# Auto-generated for Vestir fine-tune — absolute paths for Windows
train: {train.as_posix()}
val: {val.as_posix()}
test: {test.as_posix()}

nc: {nc}
{names_line}
"""
    out = dataset_dir / "data.vestir.yaml"
    out.write_text(content, encoding="utf-8")
    print(f"[ok] wrote {out}")
    return out


def resolve_device(requested: str) -> tuple[str, bool]:
    """Return (device_string, use_amp)."""
    req = (requested or "auto").lower().strip()

    if req == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                print("[device] NVIDIA CUDA detected")
                return "0", True
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                print("[device] Apple MPS detected")
                return "mps", False
        except Exception:
            pass
        try:
            import torch_directml  # noqa: F401
            print("[device] AMD DirectML available — experimental for training")
            return "dml", False
        except ImportError:
            pass
        cpus = os.cpu_count() or 4
        print(f"[device] CPU only (threads={cpus})")
        return "cpu", True

    if req in ("dml", "directml", "amd", "privateuseone"):
        return "dml", False
    if req == "mps":
        return "mps", False
    if req == "cpu":
        return "cpu", True
    return requested, req not in ("dml", "directml", "mps")


def patch_resume_target(checkpoint: Path, *, epochs: int, patience: int) -> None:
    """Ultralytics resume reads total epochs from the checkpoint, not always from train()."""
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = dict(ckpt.get("train_args") or {})
    old_epochs = int(args.get("epochs", epochs))
    old_patience = int(args.get("patience", patience))
    if old_epochs == epochs and old_patience == patience:
        return
    args["epochs"] = epochs
    args["patience"] = patience
    ckpt["train_args"] = args
    torch.save(ckpt, checkpoint)
    done = int(ckpt.get("epoch", -1)) + 1
    print(f"[resume] checkpoint target {old_epochs} -> {epochs} epochs (~{done} done)")


def train(
    *,
    zip_path: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    base_model: str,
    resume: bool,
    workers: int,
    cache: bool,
) -> Path:
    from ultralytics import YOLO

    dataset_dir = ensure_dataset(zip_path=zip_path, dataset_dir=DATASET_DIR)
    data_yaml = write_data_yaml(dataset_dir)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weights_dir = OUTPUT_DIR / "weights"
    last_pt = weights_dir / "last.pt"

    dev, amp = resolve_device(device)
    patience = min(15, max(3, epochs))

    if resume and last_pt.is_file():
        patch_resume_target(last_pt, epochs=epochs, patience=patience)
        model_path = str(last_pt)
        print(f"[resume] from {model_path}")
    else:
        model_path = base_model
        print(f"[init] base model {model_path}")

    model = YOLO(model_path)
    print(
        f"[train] epochs={epochs} imgsz={imgsz} batch={batch} "
        f"device={dev} workers={workers} amp={amp} cache={cache}"
    )
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        workers=workers,
        amp=amp,
        cache=cache,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        patience=patience,
        save=True,
        plots=True,
        verbose=True,
        resume=resume and last_pt.is_file(),
    )

    run_weights = OUTPUT_DIR / "weights"
    best = run_weights / "best.pt"
    if not best.is_file():
        candidates = list(OUTPUT_DIR.rglob("best.pt"))
        if candidates:
            best = candidates[0]

    if best.is_file():
        dest = weights_dir / "best.pt"
        weights_dir.mkdir(parents=True, exist_ok=True)
        if best.resolve() != dest.resolve():
            shutil.copy2(best, dest)
        print(f"\n[done] best weights: {dest}")
        print("       Restart backend — live scan auto-loads this model.")
        return dest

    print("[warn] best.pt not found — check", OUTPUT_DIR)
    return OUTPUT_DIR


def main() -> int:
    cpus = max(2, (os.cpu_count() or 4) - 2)

    parser = argparse.ArgumentParser(description="Fine-tune YOLO on garment-classifier dataset")
    parser.add_argument(
        "--zip",
        type=Path,
        default=None,
        help="Dataset zip path (auto: garment-classifier.v1i.yolov8.zip or data/garment-classifier-extracted.zip)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, 0, or dml (AMD experimental)")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=-1, help="-1 = auto from CPU count")
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM (faster, needs ~8GB+ free)")
    parser.add_argument(
        "--profile",
        choices=["", "amd-ryzen", "apple-silicon"],
        default="",
        help="amd-ryzen: CPU for Ryzen+AMD Windows; apple-silicon: MPS on Mac",
    )
    args = parser.parse_args()

    if args.profile == "amd-ryzen":
        args.device = "cpu"
        args.batch = min(args.batch, 4) if args.batch == 16 else args.batch
        args.imgsz = min(args.imgsz, 416) if args.imgsz == 640 else args.imgsz
        args.workers = 2 if args.workers == -1 else args.workers
        args.cache = True
        print(
            f"[profile amd-ryzen] device=cpu batch={args.batch} "
            f"imgsz={args.imgsz} workers={args.workers} cache=True"
        )
    elif args.profile == "apple-silicon":
        try:
            import torch
            args.device = "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:
            args.device = "cpu"
        args.batch = min(args.batch, 8) if args.batch == 16 else args.batch
        args.workers = 4 if args.workers == -1 else args.workers
        print(
            f"[profile apple-silicon] device={args.device} batch={args.batch} "
            f"imgsz={args.imgsz} workers={args.workers}"
        )

    workers = cpus if args.workers == -1 else args.workers

    try:
        train(
            zip_path=args.zip,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            base_model=args.model,
            resume=args.resume,
            workers=workers,
            cache=args.cache,
        )
    except Exception as exc:
        print(f"[fail] {exc}")
        if "dml" in str(args.device).lower() or args.device == "auto":
            print("[hint] DirectML training often fails on AMD. Retry with:")
            print('  python scripts/train_garment_yolo.py --profile amd-ryzen --epochs 30')
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
