from fastapi import APIRouter
from pipeline.api.upload import router as upload_router
from pipeline.api.processing import router as processing_router
from pipeline.api.selection import router as selection_router
from pipeline.api.wardrobe import router as wardrobe_router
from pipeline.api.composer import router as composer_router
from pipeline.api.matching import router as matching_router
from pipeline.api.tryon import router as tryon_router
from pipeline.api.finish_fit import router as finish_fit_router
from pipeline.api.seed import router as seed_router
from pipeline.api.vestir_addon_bridge import router as vestir_addon_router
from pipeline.api.billing_bridge import router as billing_router
from pipeline.api.bridge import router as bridge_router

api_router = APIRouter()

# Include sub-routers
api_router.include_router(upload_router)
api_router.include_router(processing_router)
api_router.include_router(selection_router)
api_router.include_router(wardrobe_router)
api_router.include_router(composer_router)
api_router.include_router(matching_router)
api_router.include_router(tryon_router)
api_router.include_router(finish_fit_router)
api_router.include_router(seed_router)
api_router.include_router(vestir_addon_router)
api_router.include_router(billing_router)
api_router.include_router(bridge_router)
