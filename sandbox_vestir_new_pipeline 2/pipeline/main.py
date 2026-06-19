import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pipeline.config import settings
from pipeline.database.storage import init_db
from pipeline.router import api_router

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

# Ensure directories are initialized
settings.storage_dir.mkdir(parents=True, exist_ok=True)

# Mount sandbox-local storage (browser assets); resolve_data_path still checks shared storage.
# Only display-safe subdirectories are served; raw ``uploads/`` (unblurred originals),
# ``debug/`` and ``gemini_cache/`` stay private.
from pipeline.services.gemini_cache_closet import served_storage_dir

_PUBLIC_STORAGE_SUBDIRS = ("crops", "aligned", "cutouts", "avatars", "tryon")
_storage_root = served_storage_dir()
for _sub in _PUBLIC_STORAGE_SUBDIRS:
    _sub_dir = _storage_root / _sub
    _sub_dir.mkdir(parents=True, exist_ok=True)
    app.mount(f"/data/storage/{_sub}", StaticFiles(directory=str(_sub_dir)), name=f"storage_{_sub}")

# Include the main API router
app.include_router(api_router)

def _sync_pipeline_next_storage() -> None:
    """vestir-addon uses pipeline_next; point it at the same storage_dir as this app."""
    try:
        import pipeline_next.config as pnc
        from pipeline_next.services import storage_service as pn_storage_mod

        pnc.settings.storage_dir = settings.storage_dir
        pnc.settings.base_dir = settings.storage_dir.parent.parent
        pnc.settings.sqlite_db_path = settings.sqlite_db_path
        pnc.settings.database_url = settings.database_url
        svc = pn_storage_mod.storage_service
        svc.storage_dir = settings.storage_dir
        svc.crops_dir = settings.storage_dir / "crops"
        svc.uploads_dir = settings.storage_dir / "uploads"
        svc.crops_dir.mkdir(parents=True, exist_ok=True)
        svc.uploads_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Vestir AI] pipeline_next storage -> {settings.storage_dir}")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] pipeline_next storage sync skipped: {exc}")


def _ensure_closet_seed() -> None:
    """Register gemini_cache PNGs as wardrobe items (copy only, no API generation)."""
    try:
        from pipeline.services.gemini_cache_closet import (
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
        elif result.get("total_files"):
            print(f"[Vestir AI] Closet: gemini_cache OK ({result['total_files']} files, none new).")
    except Exception as exc:  # noqa: BLE001
        print(f"[Vestir AI] Closet gemini_cache import skipped: {exc}")


@app.on_event("startup")
def on_startup():
    """Initializes SQLite databases and FAISS indexes on server startup."""
    print("🔮 [Vestir AI] Starting services...")
    _sync_pipeline_next_storage()
    init_db()
    _ensure_closet_seed()
    print("✅ [Vestir AI] SQLite database tables initialized.")
    print(f"✅ [Vestir AI] Static storage (HTTP): {served_storage_dir()}")
    print(f"✅ [Vestir AI] Shared storage (DB paths): {settings.storage_dir}")

@app.get("/health")
def health_check():
    """Minimal, non-revealing health payload. Implementation details only in DEBUG."""
    paths = [getattr(r, "path", "") for r in app.routes]
    payload = {
        "status": "healthy",
        "service": settings.public_service_name,
        "vestir_addon": any("/api/vestir-addon" in p for p in paths),
    }
    if settings.debug:
        from pipeline.services.model_registry import model_registry

        payload["debug"] = {
            "app_module": "pipeline.main",
            "yolo_path": settings.yolo_model_path,
            "sqlite_path": str(settings.sqlite_db_path),
            "models": model_registry.get_status(),
        }
    return payload


if __name__ == "__main__":
    import uvicorn
    # Bound to 127.0.0.1 and port 8011 as standardized
    uvicorn.run("main:app", host="127.0.0.1", port=8011, reload=True)
