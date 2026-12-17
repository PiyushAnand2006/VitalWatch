"""Single-use dispatch guard for destination-bound external payloads."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Generic, TypeVar
from uuid import UUID, uuid4

from app.privacy.digest import destination_sha256, payload_sha256
from app.privacy.engine import PiiAnalyzer
from app.privacy.store import PrivacyApprovalStore
from app.schemas.privacy import (
    DispatchOutcome,
    ExternalDestination,
    PreparedPayload,
    PrivacyStatus,
    utc_now,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

Transport = Callable[[PreparedPayload, ExternalDestination], Awaitable[T]]


@dataclass(frozen=True)
class DispatchResult(Generic[T]):
    """The dispatch outcome and, when allowed, the transport result."""

    outcome: DispatchOutcome
    value: T | None = None


class ApprovedDispatcher:
    """Make unapproved or altered outbound transmission impossible through this API."""

    def __init__(
        self,
        *,
        approvals: PrivacyApprovalStore,
        local_only: bool,
        clock: Callable[[], datetime] = utc_now,
        analyzer: PiiAnalyzer | None = None,
    ) -> None:
        self._approvals = approvals
        self._local_only = local_only
        self._clock = clock
        self._analyzer = analyzer

    async def approve_http(
        self,
        *,
        evidence_approval_id: UUID,
        request_id: str,
        destination: ExternalDestination,
        body: bytes,
    ) -> UUID | None:
        """Scan the serialized body and issue one approval within the evidence window."""
        if self._local_only or self._analyzer is None:
            return None
        try:
            parent = await self._approvals.get(evidence_approval_id)
            if (
                parent is None
                or parent.status is not PrivacyStatus.APPROVED
                or parent.request_id != request_id
                or parent.destination_digest != destination_sha256(destination)
                or parent.expires_at is None
                or parent.expires_at <= self._clock()
                or "http_request_approved" in parent.reason_codes
            ):
                return None
            if not await asyncio.to_thread(_body_is_clear, self._analyzer, body):
                return None
            approval_id = uuid4()
            await self._approvals.record(
                parent.model_copy(
                    update={
                        "approval_id": approval_id,
                        "payload_sha256": _http_digest(request_id, body),
                        "created_at": self._clock(),
                        "reason_codes": ["http_request_approved"],
                    }
                )
            )
            return approval_id
        except Exception as exc:
            logger.warning("HTTP approval blocked type=%s", type(exc).__name__)
            return None

    async def consume_http(
        self,
        *,
        approval_id: UUID,
        request_id: str,
        destination: ExternalDestination,
        body: bytes,
    ) -> bool:
        if self._local_only:
            return False
        return (
            await self._consume(
                approval_id, _http_digest(request_id, body), destination_sha256(destination)
            )
            is DispatchOutcome.DISPATCHED
        )

    async def dispatch(
        self,
        *,
        approval_id: UUID,
        payload: PreparedPayload,
        destination: ExternalDestination,
        transport: Transport[T],
    ) -> DispatchResult[T]:
        """Verify every binding, consume the approval once, then call the transport."""

        if self._local_only:
            return DispatchResult(DispatchOutcome.BLOCKED_LOCAL_ONLY)

        outcome = await self._consume(
            approval_id, payload_sha256(payload), destination_sha256(destination)
        )
        if outcome is not DispatchOutcome.DISPATCHED:
            return DispatchResult(outcome)
        return DispatchResult(outcome, await transport(payload, destination))

    async def _consume(
        self, approval_id: UUID, digest: str, destination_digest: str
    ) -> DispatchOutcome:
        try:
            record = await self._approvals.get(approval_id)
        except Exception as exc:
            logger.error("privacy dispatch store failure type=%s", type(exc).__name__)
            return DispatchOutcome.BLOCKED_STORE_FAILURE

        if record is None or record.status is not PrivacyStatus.APPROVED:
            return DispatchOutcome.BLOCKED_NOT_APPROVED
        if record.payload_sha256 != digest:
            return DispatchOutcome.BLOCKED_DIGEST_MISMATCH
        if record.destination_digest != destination_digest:
            return DispatchOutcome.BLOCKED_DESTINATION_MISMATCH

        now = self._clock()
        if record.expires_at is None or record.expires_at <= now:
            return DispatchOutcome.BLOCKED_EXPIRED

        try:
            consumed = await self._approvals.consume(
                approval_id,
                payload_sha256=digest,
                destination_digest=destination_digest,
                now=now,
            )
        except Exception as exc:
            logger.error("privacy dispatch consume failure type=%s", type(exc).__name__)
            return DispatchOutcome.BLOCKED_STORE_FAILURE
        if not consumed:
            return DispatchOutcome.BLOCKED_CONSUMED

        return DispatchOutcome.DISPATCHED


def _http_digest(request_id: str, body: bytes) -> str:
    return sha256(
        b"http-request\0" + json.dumps(request_id).encode("utf-8") + b"\0" + body
    ).hexdigest()


def _body_is_clear(analyzer: PiiAnalyzer, body: bytes) -> bool:
    """Scan decoded JSON strings so wire escaping cannot hide identifiers."""

    def clear(value: object) -> bool:
        if isinstance(value, str):
            for entity in analyzer.analyze(value):
                text = value[entity.start : entity.end].casefold()
                # A lab unit can be tagged as an organization. Only accept the
                # exact unit in a structured unit field or after a measured value.
                if (
                    entity.entity_type == "ORGANIZATION"
                    and value[entity.start : entity.end] == "U/L"
                    and re.search(r'(?:"unit"\s*:\s*"|\d\s+)$', value[: entity.start])
                    and not re.match(r"\w", value[entity.end :])
                ):
                    continue
                # Presidio can classify static prompt and schema words as identifiers.
                if (entity.entity_type, text) in {
                    ("PERSON", "explainer"),
                    ("ORGANIZATION", "synthesize"),
                    ("PERSON", "json"),
                    ("ORGANIZATION", "ref"),
                    ("FACILITY", "lab"),
                }:
                    continue
                if entity.entity_type == "DATE_TIME" and re.fullmatch(
                    r"[0-9]{4}-(?:0[1-9]|1[0-2])", text
                ):
                    continue
                return False
            return True
        if isinstance(value, dict):
            return all(clear(key) and clear(item) for key, item in value.items())
        if isinstance(value, list):
            return all(clear(item) for item in value)
        return True

    return clear(json.loads(body))
