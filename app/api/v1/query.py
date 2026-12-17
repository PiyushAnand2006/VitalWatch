"""Authorized retrieval, verified query, and conversation deletion endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response

from app.api.v1.documents import _audited_authorized_user
from app.core.auth import AuthenticatedUser
from app.core.exceptions import AppError
from app.core.request_context import get_request_id
from app.schemas.errors import ErrorResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.query import QueryRequest, QueryResponse
from app.services.query import QueryService

router = APIRouter(
    prefix="/patients/{patient_id}",
    tags=["query"],
    responses={code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 422, 500, 503)},
)
User = Annotated[AuthenticatedUser, Depends(_audited_authorized_user)]


async def service(request: Request, user: AuthenticatedUser) -> QueryService:
    try:
        replay = await request.app.state.replay.session(user.session_id or user.user_id)
    except AppError:
        replay = None  # Reports-only explanations still work without the replay bundle.
    return QueryService(
        request.app.state.retrieval_service,
        request.app.state.evidence_compiler,
        request.app.state.orchestration,
        request.app.state.conversations,
        replay,
    )


@router.post(
    "/retrieve",
    response_model=EvidencePackage,
    summary="Retrieve local authorized evidence without external calls",
)
async def retrieve(
    request: Request, patient_id: str, body: QueryRequest, user: User
) -> EvidencePackage:
    result = await (await service(request, user)).retrieve(patient_id, body)
    await request.app.state.audit_service.record(
        "query.retrieve", "success", actor_ref=user.user_id, resource_type="patient"
    )
    return result


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Retrieve evidence and return a verified explanation or typed abstention",
)
async def query(request: Request, patient_id: str, body: QueryRequest, user: User) -> QueryResponse:
    result = await (await service(request, user)).query(
        patient_id, body, get_request_id(), user.user_id
    )
    await request.app.state.audit_service.record(
        "query.run",
        "success",
        reason_code=result.result.status.value,
        actor_ref=user.user_id,
        resource_type="patient",
    )
    return result


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    request: Request, patient_id: str, conversation_id: UUID, user: User
) -> Response:
    if not await request.app.state.conversations.delete(user.user_id, patient_id, conversation_id):
        raise AppError(404, "conversation_not_found", "The conversation was not found.")
    await request.app.state.audit_service.record(
        "conversation.delete", "success", actor_ref=user.user_id, resource_type="patient"
    )
    return Response(status_code=204)
