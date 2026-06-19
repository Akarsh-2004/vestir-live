from fastapi import APIRouter
from pipeline_next.api.upload import router as upload_router
from pipeline_next.api.processing import router as processing_router
from pipeline_next.api.selection import router as selection_router
from pipeline_next.api.wardrobe import router as wardrobe_router
from pipeline_next.api.composer import router as composer_router
from pipeline_next.api.matching import router as matching_router
from pipeline_next.api.tryon import router as tryon_router
from pipeline_next.api.finish_fit import router as finish_fit_router
from pipeline_next.api.seed import router as seed_router
from pipeline_next.api.vestir_addon import router as vestir_addon_router
from pipeline_next.api.bridge import router as bridge_router
from pipeline_next.api.billing import router as billing_router
from pipeline_next.api.profile import router as profile_router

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
api_router.include_router(bridge_router)
api_router.include_router(billing_router)
api_router.include_router(profile_router)
