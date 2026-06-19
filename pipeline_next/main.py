import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pipeline_next.config import settings
from pipeline_next.database.storage import init_db
from pipeline_next.router import api_router

# Generic, vendor-neutral metadata. Interactive docs / OpenAPI schema are disabled
# unless explicitly enabled, so the framework and route surface stay private.
app = FastAPI(
    title=settings.public_service_name,
    description="",
    version="",
    docs_url="/docs" if settings.expose_api_docs else None,
    redoc_url="/redoc" if settings.expose_api_docs else None,
    openapi_url="/openapi.json" if settings.expose_api_docs else None,
)


@app.middleware("http")
async def _scrub_fingerprint_headers(request: Request, call_next):
    """Replace/strip headers that reveal the underlying tech stack."""
    response = await call_next(request)
    response.headers["Server"] = settings.public_server_header
    for header in ("x-powered-by", "x-process-time", "x-fastapi"):
        if header in response.headers:
            del response.headers[header]
    return response


_allow_credentials = settings.cors_allow_origins != ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.supabase_jwt_secret:
    from pipeline_next.middleware.supabase_auth import SupabaseAuthMiddleware

    app.add_middleware(SupabaseAuthMiddleware)

# Ensure directories are initialized
settings.storage_dir.mkdir(parents=True, exist_ok=True)

from pipeline_next.services.gemini_cache_closet import served_storage_dir

# Only mount display-safe subdirectories. The raw ``uploads/`` directory holds
# original, unblurred photos and must never be publicly served; ``debug/`` and
# ``gemini_cache/`` are internal-only. Face blur is enforced before display.
_PUBLIC_STORAGE_SUBDIRS = ("crops", "aligned", "cutouts", "avatars", "tryon")
_storage_root = served_storage_dir()
for _sub in _PUBLIC_STORAGE_SUBDIRS:
    _sub_dir = _storage_root / _sub
    _sub_dir.mkdir(parents=True, exist_ok=True)
    app.mount(f"/data/storage/{_sub}", StaticFiles(directory=str(_sub_dir)), name=f"storage_{_sub}")

# Include the main API router
app.include_router(api_router)

def _ensure_closet_seed() -> None:
    try:
        from pipeline_next.services.gemini_cache_closet import (
            import_gemini_cache_closet,
            reclassify_gemini_cache_slots,
            repair_wardrobe_image_paths,
            sync_gem_images_to_served_storage,
        )

        result = import_gemini_cache_closet()
        reclassified = reclassify_gemini_cache_slots()
        synced = sync_gem_images_to_served_storage()
        repaired = repair_wardrobe_image_paths()
        if reclassified:
            print(f"✅ [Vestir AI] Closet: reclassified {reclassified} gemini_cache slot(s).")
        if synced:
            print(f"✅ [Vestir AI] Closet: synced {synced} image(s) to served storage.")
        if repaired:
            print(f"✅ [Vestir AI] Closet: repaired {repaired} image path(s).")
        if result.get("imported"):
            print(
                f"✅ [Vestir AI] Closet: imported {result['imported']} garment(s) "
                f"from gemini_cache ({result.get('cache_dir', '')})."
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] Closet gemini_cache import skipped: {exc}")


def _warm_ml_models() -> None:
    """Background-download SCHP + warm SegFormer + YOLO on persistent Render storage."""
    _prefetch_schp_checkpoint()
    try:
        from pipeline_next.detectors.yolo_detector import yolo_detector

        yolo_detector.get_model()
        print(f"✅ [Vestir AI] YOLO warmed up ({settings.yolo_model_path})")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] YOLO warmup skipped: {exc}")
    try:
        from pipeline_next.services.model_registry import model_registry

        if model_registry.get_segformer() is not None:
            print("✅ [Vestir AI] SegFormer-B2 warmed up")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] SegFormer warmup skipped: {exc}")
    try:
        from pipeline_next.services.model_registry import model_registry

        if model_registry.get_fashn_parser() is not None:
            print("✅ [Vestir AI] FASHN human parser warmed up")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] FASHN warmup skipped: {exc}")


def _prefetch_schp_checkpoint() -> None:
    """Background-download SCHP weights to persistent storage (Render /var/data)."""
    try:
        from pipeline_next.parsing.schp.model_loader import schp_model_loader

        if schp_model_loader.model_path.exists():
            return
        schp_model_loader._download_weights()
        print(f"✅ [Vestir AI] SCHP checkpoint cached at {schp_model_loader.model_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] SCHP prefetch skipped (geometric fallback remains available): {exc}")


@app.on_event("startup")
def on_startup():
    """Initializes SQLite databases and FAISS indexes on server startup."""
    import threading

    print("🔮 [Vestir AI] Starting services...")
    init_db()
    _ensure_closet_seed()
    if settings.data_dir != settings.base_dir:
        threading.Thread(target=_warm_ml_models, daemon=True).start()
    print("✅ [Vestir AI] SQLite database tables initialized.")
    print(f"✅ [Vestir AI] Static storage (HTTP): {served_storage_dir()}")

@app.get("/health")
def health_check():
    """Minimal, non-revealing health payload for clients/load balancers.

    Implementation details (paths, model registry) are only included when
    ``DEBUG`` is on, so production responses don't leak the tech stack.
    """
    paths = [getattr(r, "path", "") for r in app.routes]
    payload = {
        "status": "healthy",
        "service": settings.public_service_name,
        "vestir_addon": any("/api/vestir-addon" in p for p in paths),
        "supabase": settings.supabase_configured,
        "auth_required": settings.supabase_auth_required,
    }
    if settings.debug:
        from pipeline_next.services.model_registry import model_registry

        payload["debug"] = {
            "app_module": "pipeline_next.main",
            "yolo_path": settings.yolo_model_path,
            "sqlite_path": str(settings.sqlite_db_path),
            "models": model_registry.get_status(),
        }
    return payload


if __name__ == "__main__":
    import uvicorn
    # Bound to 127.0.0.1 and port 8011 as standardized
    uvicorn.run("main:app", host="127.0.0.1", port=8011, reload=True)
