import os
from pathlib import Path
from typing import Optional


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader used to keep configuration in sync between the
    direct-Python scripts and the uvicorn-launched backend.

    We deliberately avoid the `python-dotenv` dependency since the .env file
    here is tiny and we already have a one-line parser elsewhere in the repo.
    """
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                # First dotenv file wins based on _dotenv_candidates() order.
                os.environ[key] = value
    except Exception as exc:  # noqa: BLE001 - best-effort, never block startup
        print(f"[config] failed to parse {env_path}: {exc}")


def _dotenv_candidates(base_dir: Path) -> list[Path]:
    """Known .env locations for the primary pipeline_next backend."""
    return [
        base_dir / "vestir" / ".env",
        base_dir / ".env",
        base_dir / "sandbox_vestir_new_pipeline 2" / ".env",
    ]


def _load_all_dotenv() -> None:
    """Load env vars from every existing candidate; first file wins per key."""
    base_dir = Path(__file__).resolve().parent.parent
    # When this module is imported from mirrored sandbox trees, move up to the
    # monorepo root so candidate paths resolve consistently.
    monorepo_root = base_dir
    if (base_dir / "pipeline").is_dir() and not (base_dir / "pipeline_next").is_dir():
        monorepo_root = base_dir.parent
    loaded: list[Path] = []
    for env_path in _dotenv_candidates(monorepo_root):
        if env_path.is_file():
            _load_dotenv(env_path)
            loaded.append(env_path)
    if loaded:
        names = ", ".join(p.relative_to(monorepo_root).as_posix() for p in loaded)
        print(f"[config] loaded .env from: {names}")


# Load .env before any settings are read so Settings sees the variables.
_load_all_dotenv()


class Settings:
    def __init__(self):
        # Base Paths
        self.base_dir: Path = Path(__file__).resolve().parent.parent
        self._repo_root: Path = self.base_dir.parent

        # Production (Render): mount persistent disk and set DATA_DIR=/var/data
        self.data_dir: Path = Path(os.getenv("DATA_DIR", str(self.base_dir)))
        _local_storage = self.base_dir / "data" / "storage"
        _shared_storage = self._repo_root / "data" / "storage"
        self._local_storage_dir: Path = _local_storage

        if os.getenv("STORAGE_DIR"):
            self.storage_dir = Path(os.getenv("STORAGE_DIR", ""))
        elif self.data_dir != self.base_dir:
            self.storage_dir = self.data_dir / "data" / "storage"
        elif _shared_storage.is_dir():
            self.storage_dir = _shared_storage
        else:
            self.storage_dir = _local_storage

        if os.getenv("VECTOR_INDEX_DIR"):
            self.vector_index_dir = Path(os.getenv("VECTOR_INDEX_DIR", ""))
        elif self.data_dir != self.base_dir:
            self.vector_index_dir = self.data_dir / "data" / "vector"
        else:
            self.vector_index_dir = self.base_dir / "data" / "vector"

        if os.getenv("SQLITE_DB_PATH"):
            self.sqlite_db_path: Path = Path(os.getenv("SQLITE_DB_PATH", ""))
        elif self.data_dir != self.base_dir:
            self.sqlite_db_path = self.data_dir / "wardrobe.db"
        else:
            self.sqlite_db_path = self.base_dir / "wardrobe.db"
        
        # Ensure directories exist
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.vector_index_dir.mkdir(parents=True, exist_ok=True)
        
        # Config & DB Settings
        self.debug: bool = os.getenv("DEBUG", "True").lower() == "true"

        # Public-facing surface hardening (hide implementation details from clients)
        # Comma-separated allowlist; "*" only as an explicit opt-in (avoid for production).
        _origins = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
        self.cors_allow_origins: list[str] = (
            ["*"] if _origins == "*" else [o.strip() for o in _origins.split(",") if o.strip()]
        )
        # Expose interactive API docs / OpenAPI schema only when explicitly enabled.
        self.expose_api_docs: bool = os.getenv("EXPOSE_API_DOCS", "0").lower() in ("1", "true", "yes")
        # Generic service name returned to clients (no framework/model hints).
        self.public_service_name: str = os.getenv("PUBLIC_SERVICE_NAME", "Vestir API")
        self.public_server_header: str = os.getenv("PUBLIC_SERVER_HEADER", "Vestir")
        self.database_url: str = os.getenv(
            "DATABASE_URL",
            f"sqlite:///{self.sqlite_db_path}",
        )

        # Supabase (auth + optional storage; Postgres migration is optional later)
        self.supabase_url: str = (
            os.getenv("SUPABASE_URL", "")
            or os.getenv("VESTIR_SUPABASE_URL", "https://lpmmverqtixejgbgcvkk.supabase.co")
        ).rstrip("/")
        self.supabase_service_role_key: str = (
            os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
            or os.getenv("VESTIR_INTEGRATION_SERVICE_ROLE", "")
        )
        self.supabase_jwt_secret: str = (
            os.getenv("SUPABASE_JWT_SECRET", "")
            or os.getenv("CURRENT_JWT_KEY", "")
        )
        self.supabase_storage_bucket: str = os.getenv("SUPABASE_STORAGE_BUCKET", "wardrobe")
        self.supabase_auth_required: bool = os.getenv("SUPABASE_AUTH_REQUIRED", "0").lower() in (
            "1",
            "true",
            "yes",
        )
        self.supabase_configured: bool = bool(self.supabase_url and self.supabase_service_role_key)
        
        # Model Identifiers
        self.yolo_model_path: str = os.getenv("YOLO_MODEL_PATH", str(self.base_dir / "yolo11n-seg.pt"))
        if not Path(self.yolo_model_path).exists():
            # Fall back to automatic download
            self.yolo_model_path = "yolo11s-seg.pt"
            
        self.gemini_api_key: str = (
            os.getenv("GEMINI_API_KEY_PAID", "")
            or os.getenv("GEMINI_API_KEY", "")
            or os.getenv("GOOGLE_API_KEY", "")
        )
        self.gemini_text_model: str = (
            os.getenv("GEMINI_TEXT_MODEL", "")
            or os.getenv("GEMINI_MODEL", "")
            or "gemini-3.5-flash"
        ).strip()

        # Identity try-on: Gemini is the real generator; OpenCV paste is opt-in preview only.
        self.allow_opencv_tryon_fallback: bool = (
            os.getenv("ALLOW_OPENCV_TRYON_FALLBACK", "0").lower() in ("1", "true", "yes")
        )
        self.instantid_enabled: bool = (
            os.getenv("INSTANTID_ENABLED", "0").lower() in ("1", "true", "yes")
        )
        
        # FASHN cloud API (background-remove etc.) — key from .env as FASHION_API_KEY.
        self.fashion_api_key: str = (
            os.getenv("FASHION_API_KEY", "")
            or os.getenv("FASHN_API_KEY", "")
        ).strip()

        # Human parsing — FASHN human parser for worn flows; SCHP remains fallback.
        self.human_parser_primary: str = os.getenv("HUMAN_PARSER_PRIMARY", "fashn").strip().lower()
        self.fashn_model_id: str = os.getenv(
            "FASHN_MODEL_ID", "fashn-ai/fashn-human-parser"
        ).strip()
        self.fashn_confidence_threshold: float = float(os.getenv("FASHN_CONFIDENCE_THRESHOLD", "0.35"))
        # Worn parse: YOLO → FASHN API garment isolation → Gemini metadata.
        self.fashn_gemini_parse: bool = os.getenv(
            "FASHN_GEMINI_PARSE", "1"
        ).lower() in ("1", "true", "yes")
        # When set (default with API key), FASHN cloud background-remove parses each garment crop.
        self.fashn_parse_via_api: bool = os.getenv(
            "FASHN_PARSE_VIA_API", "1" if self.fashion_api_key else "0"
        ).lower() in ("1", "true", "yes")
        self.fashn_api_bg_remove: bool = os.getenv(
            "FASHN_API_BG_REMOVE", "1" if self.fashion_api_key else "0"
        ).lower() in ("1", "true", "yes")
        self.fashn_cutout_quality_min: float = float(
            os.getenv("FASHN_CUTOUT_QUALITY_MIN", "0.45")
        )
        self.segformer_confidence_min: float = float(
            os.getenv("SEGFORMER_CONFIDENCE_MIN", "0.35")
        )
        # Worn addon: FASHN human-parser is primary; clothes SegFormer-B2 only on fallback.
        self.worn_segformer_fallback: bool = os.getenv(
            "WORN_SEGFORMER_FALLBACK", "0"
        ).lower() in ("1", "true", "yes")

        # SCHP & SAM2 Semantic Refinement settings
        self.schp_confidence_threshold: float = float(os.getenv("SCHP_CONFIDENCE_THRESHOLD", "0.25"))
        self.min_component_area: int = int(os.getenv("MIN_COMPONENT_AREA", "250"))
        self.mask_smoothing_kernel: int = int(os.getenv("MASK_SMOOTHING_KERNEL", "5"))
        self.sam_refinement_padding: int = int(os.getenv("SAM_REFINEMENT_PADDING", "8"))
        self.max_garment_overlap: float = float(os.getenv("MAX_GARMENT_OVERLAP", "0.15"))
        self.debug_exports_enabled: bool = os.getenv("DEBUG_EXPORTS_ENABLED", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.worn_extraction_debug: bool = os.getenv(
            "WORN_EXTRACTION_DEBUG",
            "1" if self.debug_exports_enabled else "0",
        ).lower() in ("1", "true", "yes")
        self.worn_mask_min_coverage: float = float(os.getenv("WORN_MASK_MIN_COVERAGE", "0.28"))
        self.worn_mask_min_height_ratio: float = float(os.getenv("WORN_MASK_MIN_HEIGHT_RATIO", "0.25"))
        self.worn_mask_max_aspect: float = float(os.getenv("WORN_MASK_MAX_ASPECT", "4.0"))
        self.worn_mask_max_components: int = int(os.getenv("WORN_MASK_MAX_COMPONENTS", "3"))
        
        # High-Precision Waist Splits and Foot Plausibility settings
        self.waist_split_iou_trigger: float = 0.30
        self.same_color_delta_e_threshold: float = 15.0
        self.foot_plausibility_min_centroid_y: float = 0.88
        self.foot_plausibility_min_horizontal_spread: float = 0.10

        # Gemini segmenter: YOLO bbox + Gemini metadata + Gemini image-edit cutouts (no CV masks).
        _gemini_seg_default = "0" if self.fashn_gemini_parse else "1"
        self.gemini_segmenter_only: bool = os.getenv(
            "GEMINI_SEGMENTER_ONLY",
            os.getenv("ADDON_GEMINI_PARSE_ONLY", _gemini_seg_default),
        ).lower() in ("1", "true", "yes")
        # Addon: Gemini-only parse after YOLO person selection (skips SegFormer/SCHP/fine_parser).
        self.addon_gemini_parse_only: bool = os.getenv(
            "ADDON_GEMINI_PARSE_ONLY",
            "0" if self.fashn_gemini_parse else ("1" if self.gemini_segmenter_only else "0"),
        ).lower() in ("1", "true", "yes")
        # Addon: always pair SCHP masks with SegFormer clothing crops/evidence (set 0 to disable).
        self.addon_segformer_crop_pass: bool = os.getenv(
            "ADDON_SEGFORMER_CROP_PASS", "0" if self.addon_gemini_parse_only else "1"
        ).lower() in ("1", "true", "yes")
        self.addon_crop_purity_min: float = float(
            os.getenv("ADDON_CROP_PURITY_MIN", "0.60")
        )
        # Gemini review runs for all garments unless set above 1.0 (not recommended).
        self.addon_gemini_review_min_confidence: float = float(
            os.getenv("ADDON_GEMINI_REVIEW_MIN_CONFIDENCE", "0.0")
        )
        self.addon_review_min_relative_area: float = float(
            os.getenv("ADDON_REVIEW_MIN_RELATIVE_AREA", "0.42")
        )

        # Live wardrobe rail scan (tap-to-save)
        self.live_scan_detect_interval: int = int(os.getenv("LIVE_SCAN_DETECT_INTERVAL", "3"))
        self.live_scan_frame_max_width: int = int(os.getenv("LIVE_SCAN_FRAME_MAX_WIDTH", "640"))
        self.live_scan_vision_only: bool = os.getenv(
            "LIVE_SCAN_VISION_ONLY", "0"
        ).lower() in ("1", "true", "yes")
        self.live_scan_sam_crops: bool = os.getenv(
            "LIVE_SCAN_SAM_CROPS", "1"
        ).lower() in ("1", "true", "yes")
        # gemini_on_capture now means "run Gemini when user taps a garment"
        self.live_scan_gemini_on_capture: bool = os.getenv(
            "LIVE_SCAN_GEMINI_ON_CAPTURE", "1" if self.gemini_api_key else "0"
        ).lower() in ("1", "true", "yes")
        self.live_scan_scene_filter_enabled: bool = os.getenv(
            "LIVE_SCAN_SCENE_FILTER", "1"
        ).lower() in ("1", "true", "yes")
        self.live_scan_frame_buffer_size: int = int(
            os.getenv("LIVE_SCAN_FRAME_BUFFER_SIZE", "30")
        )
        self.live_scan_min_quality_for_gemini: float = float(
            os.getenv("LIVE_SCAN_MIN_QUALITY_FOR_GEMINI", "0.6")
        )
        self.live_scan_ready_score: float = float(
            os.getenv("LIVE_SCAN_READY_SCORE", "0.85")
        )
        self.live_scan_gemini_send_context: bool = os.getenv(
            "LIVE_SCAN_GEMINI_SEND_CONTEXT", "1"
        ).lower() in ("1", "true", "yes")
        # Perception stack backends
        self.live_scan_detector_backend: str = os.getenv(
            "LIVE_SCAN_DETECTOR_BACKEND", "fashion"
        ).lower()
        self.live_scan_segmentation_backend: str = os.getenv(
            "LIVE_SCAN_SEGMENTATION_BACKEND", "fastsam"
        ).lower()
        self.live_scan_matting_backend: str = os.getenv(
            "LIVE_SCAN_MATTING_BACKEND", "refine"
        ).lower()
        self.live_scan_validator_backend: str = os.getenv(
            "LIVE_SCAN_VALIDATOR_BACKEND", "clip"
        ).lower()
        self.live_scan_tracker_backend: str = os.getenv(
            "LIVE_SCAN_TRACKER_BACKEND", "bytetrack"
        ).lower()
        self.live_scan_min_garment_confidence: float = float(
            os.getenv("LIVE_SCAN_MIN_GARMENT_CONFIDENCE", "0.55")
        )
        self.live_scan_min_completeness: float = float(
            os.getenv("LIVE_SCAN_MIN_COMPLETENESS", "0.55")
        )
        self.live_scan_dedup_threshold: float = float(
            os.getenv("LIVE_SCAN_DEDUP_THRESHOLD", "0.92")
        )
        self.live_scan_temporal_mask_frames: int = int(
            os.getenv("LIVE_SCAN_TEMPORAL_MASK_FRAMES", "15")
        )
        self.live_scan_heavy_models_on: str = os.getenv(
            "LIVE_SCAN_HEAVY_MODELS_ON", "tap_only"
        ).lower()
        # Fine-tuned Roboflow garment-classifier YOLO (see scripts/train_garment_yolo.py)
        self.live_scan_fashion_yolo_path: str = os.getenv("LIVE_SCAN_FASHION_YOLO_PATH", "")
        # Effortless live scan (see docs/live_scan_maturity_plan.md)
        self.live_scan_capture_mode: str = os.getenv("LIVE_SCAN_CAPTURE_MODE", "auto").lower()
        self.live_scan_dev_overlay: bool = os.getenv("LIVE_SCAN_DEV_OVERLAY", "0").lower() in (
            "1", "true", "yes",
        )
        self.live_scan_stable_frames: int = int(os.getenv("LIVE_SCAN_STABLE_FRAMES", "3"))
        self.live_scan_auto_stable_frames: int = int(
            os.getenv("LIVE_SCAN_AUTO_STABLE_FRAMES", "8")
        )
        self.live_scan_motion_stop_frames: int = int(
            os.getenv("LIVE_SCAN_MOTION_STOP_FRAMES", "6")
        )
        self.live_scan_auto_save_confidence: float = float(
            os.getenv("LIVE_SCAN_AUTO_SAVE_CONFIDENCE", "0.72")
        )
        self.live_scan_tray_poll_ms: int = int(os.getenv("LIVE_SCAN_TRAY_POLL_MS", "800"))
        self.live_scan_bbox_smooth_alpha: float = float(
            os.getenv("LIVE_SCAN_BBOX_SMOOTH_ALPHA", "0.4")
        )

        # Paywall (Vestir Pro — $9.99/mo via RevenueCat; Stripe fallback for web dev)
        self.stripe_secret_key: str = os.getenv("STRIPE_SECRET_KEY", "")
        self.paywall_price_cents: int = int(os.getenv("PAYWALL_PRICE_CENTS", "999"))
        self.paywall_billing_type: str = os.getenv("PAYWALL_BILLING_TYPE", "subscription")
        self.paywall_enabled: bool = os.getenv("PAYWALL_ENABLED", "1").lower() in (
            "1",
            "true",
            "yes",
        )
        self.frontend_url: str = os.getenv("FRONTEND_URL", "http://127.0.0.1:5188")
        self.revenuecat_entitlement_id: str = os.getenv("REVENUECAT_ENTITLEMENT_ID", "Vestir Pro")
        self.revenuecat_webhook_secret: str = os.getenv("REVENUECAT_WEBHOOK_SECRET", "")
        self.revenuecat_secret_api_key: str = (
            os.getenv("REVENUECAT_SECRET_API_KEY", "")
            or os.getenv("REVENUECAT_API_KEY", "")
        )
        self.revenuecat_subscription_required: bool = os.getenv(
            "REVENUECAT_SUBSCRIPTION_REQUIRED", "0"
        ).lower() in ("1", "true", "yes")

        # Local dev: bypass auth gates even when vestir/.env has SUPABASE_AUTH_REQUIRED=1
        if os.getenv("DEV_SKIP_AUTH", "0").lower() in ("1", "true", "yes"):
            self.supabase_auth_required = False
            self.revenuecat_subscription_required = False

    def resolve_data_path(self, relative: str) -> Path:
        """Map DB ``image_path`` values to an on-disk path (shared or sandbox storage)."""
        rel = relative.replace("\\", "/").lstrip("/")
        candidates: list[Path] = []
        if rel.startswith("data/storage/") or "data/storage/" in rel:
            suffix = rel.split("data/storage/", 1)[1]
            candidates.append(self.storage_dir / suffix)
            if self._local_storage_dir != self.storage_dir:
                candidates.append(self._local_storage_dir / suffix)
            if self.data_dir != self.base_dir:
                render_storage = self.data_dir / "data" / "storage"
                if render_storage != self.storage_dir:
                    candidates.append(render_storage / suffix)
        else:
            candidates.append(self.base_dir / rel)
            candidates.append(self.storage_dir / rel)
            if "/" not in rel:
                candidates.append(self.storage_dir / rel)
                candidates.append(self._local_storage_dir / rel)
        for path in candidates:
            if path.exists():
                return path
        return candidates[0] if candidates else self.base_dir / rel

    def gemini_generate_content_url(self, api_key: str, model: Optional[str] = None) -> str:
        """REST URL for Gemini text/multimodal generateContent (same key as 2.5)."""
        model_id = (model or self.gemini_text_model or "gemini-3.5-flash").strip()
        return (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_id}:generateContent?key={api_key}"
        )

settings = Settings()
