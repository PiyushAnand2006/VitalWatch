"""Version 1 API router."""

from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.documents import router as documents_router
from app.api.v1.health import router as health_router
from app.api.v1.providers import router as providers_router
from app.api.v1.query import router as query_router
from app.api.v1.replay import router as replay_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(auth_router)
api_v1_router.include_router(providers_router)
api_v1_router.include_router(documents_router)

api_v1_router.include_router(query_router)
api_v1_router.include_router(replay_router)
