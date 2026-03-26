"""V1 API routers."""

from fastapi import APIRouter

from inforag.routers.v1.batch import router as batch_router
from inforag.routers.v1.health import router as health_router
from inforag.routers.v1.images import router as images_router
from inforag.routers.v1.kb_graph import router as kb_graph_router
from inforag.routers.v1.knowledgebases import router as knowledgebases_router
from inforag.routers.v1.multi_query import router as multi_query_router

router = APIRouter()

router.include_router(health_router, tags=["Health"])
router.include_router(multi_query_router, prefix="/knowledgebases", tags=["Multi-KB Query"])
router.include_router(batch_router, prefix="/knowledgebases", tags=["Batch Operations"])
router.include_router(kb_graph_router, prefix="/knowledgebases", tags=["Knowledge Graph"])
router.include_router(images_router, prefix="/images", tags=["Images"])
router.include_router(knowledgebases_router, prefix="/knowledgebases", tags=["Knowledgebases"])
