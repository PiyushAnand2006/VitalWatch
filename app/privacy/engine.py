"""Fail-closed Microsoft Presidio analyzer adapter.

Presidio and its spaCy model are loaded lazily so the application can start without
them. Any initialization or analysis failure is surfaced as a typed error that the
privacy gate converts into a rejection with zero outbound calls.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from app.privacy.recognizers import build_custom_recognizers
from app.services.evidence import LAB_ALIASES
from app.services.temporal_evidence import RISK_NAME, VITAL_NAMES

logger = logging.getLogger(__name__)

LANGUAGE = "en"

# spaCy NER tags lab names ("Potassium" -> ORGANIZATION, "Creatinine" -> LOCATION) and
# evidence refs as identifiers, which garbled debate material and blocked every revision.
# A span is dropped only when it, or the whole whitespace/quote-delimited token holding it
# ("x10^9/L", "2026-05"), is exactly this vocabulary; "2026-05-14" or "John" stay flagged.
_CLINICAL_TERMS = frozenset(
    {
        *LAB_ALIASES,
        *(name.casefold() for name in LAB_ALIASES.values()),
        *("dl", "mg/dl", "g/dl", "mmol/l", "u/l"),
        # Replay vital names and each of their words ("Oxygen" was tagged as a PERSON).
        *(
            term
            for name in (*VITAL_NAMES.values(), RISK_NAME)
            for term in (name.casefold(), *name.casefold().split())
        ),
    }
)
_NON_IDENTIFYING_SPAN = re.compile(
    r"\[?EV_\d+\]?|\d{4}-(?:0[1-9]|1[0-2])|[x×]\s*10\^?\d+/[a-z]+"
    # Relative replay hours since admission, e.g. "between hour 50 and hour 53".
    r"|(?:(?:between|at|from|to|and|by|the|over)\s+)*hours?"
    r"(?:\s+(?:\d{1,3}|between|at|from|to|and|by|the|hours?))*",
    re.IGNORECASE,
)
_TOKEN_EDGE = re.compile(r"[\s\"'(),\[\]{}]")
# Tokens our own redaction vault emits ("[PERSON_1]"); they already replaced the value.
_PLACEHOLDER = re.compile(r"\[[A-Z][A-Z_]*_\d+\]")

# These are the only entities the privacy pipeline will ever detect and tokenize.
ALLOWED_ENTITIES: frozenset[str] = frozenset(
    {
        "ADDRESS",
        "AGE",
        "CREDIT_CARD",
        "DATE_OF_BIRTH",
        "DATE_TIME",
        "EMAIL",
        "EMAIL_ADDRESS",
        "FACILITY",
        "GOVERNMENT_ID",
        "IBAN_CODE",
        "ID",
        "INTERNAL_ID",
        "IP_ADDRESS",
        "LOCATION",
        "MEDICAL_ID",
        "MEDICAL_LICENSE",
        "MEDICAL_RECORD_NUMBER",
        "NRP",
        "ORGANIZATION",
        "PERSON",
        "PHONE_NUMBER",
        "UK_NHS",
        "URL",
        "US_BANK_NUMBER",
        "US_DRIVER_LICENSE",
        "US_ITIN",
        "US_PASSPORT",
        "US_SSN",
    }
)


class PiiAnalyzerUnavailable(RuntimeError):
    """Presidio or its local NLP model could not be initialized."""


class PiiAnalysisError(RuntimeError):
    """Presidio failed while analyzing text."""


@dataclass(frozen=True)
class PiiEntity:
    """One detected identifier span in the source text."""

    entity_type: str
    start: int
    end: int
    score: float


class PiiAnalyzer(Protocol):
    """Minimal synchronous analyzer contract used by the privacy gate."""

    def analyze(self, text: str) -> list[PiiEntity]:
        """Return identifier spans for the given untrusted text."""

        ...


def _is_vocabulary(span: str) -> bool:
    stripped = span.strip().rstrip(".:;")
    return (
        stripped.casefold() in _CLINICAL_TERMS
        or _NON_IDENTIFYING_SPAN.fullmatch(stripped) is not None
    )


def _is_clinical_vocabulary(text: str, start: int, end: int) -> bool:
    left = start
    while left > 0 and not _TOKEN_EDGE.match(text[left - 1]):
        left -= 1
    right = end
    while right < len(text) and not _TOKEN_EDGE.match(text[right]):
        right += 1
    previous = re.search(r"(\w+)\s+$", text[:left])  # "hour" before a bare "49"
    return (
        _is_vocabulary(text[start:end])
        or _is_vocabulary(text[left:right])
        or (previous is not None and _is_vocabulary(f"{previous.group(1)} {text[left:right]}"))
    )


class PresidioPiiAnalyzer:
    """Thread-safe, lazily initialized Presidio analyzer."""

    def __init__(
        self,
        *,
        model_name: str = "en_core_web_sm",
        score_threshold: float = 0.5,
    ) -> None:
        self._model_name = model_name
        self._score_threshold = score_threshold
        self._engine: Any | None = None
        self._supported_entities: frozenset[str] = frozenset()
        self._lock = threading.Lock()

    def analyze(self, text: str) -> list[PiiEntity]:
        """Analyze text, raising typed errors instead of leaking exception details."""

        if not text.strip():
            return []
        try:
            engine, supported = self._get_engine()
        except PiiAnalyzerUnavailable:
            raise
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise PiiAnalyzerUnavailable("Presidio initialization failed") from exc
        try:
            results = engine.analyze(
                text=text,
                language=LANGUAGE,
                entities=sorted(supported),
                score_threshold=self._score_threshold,
            )
        except Exception as exc:
            raise PiiAnalysisError("Presidio analysis failed") from exc
        placeholders = [match.span() for match in _PLACEHOLDER.finditer(text)]
        return [
            PiiEntity(
                entity_type=str(result.entity_type),
                start=int(result.start),
                end=int(result.end),
                score=float(result.score),
            )
            for result in results
            if not _is_clinical_vocabulary(text, int(result.start), int(result.end))
            and not any(start <= result.start and result.end <= end for start, end in placeholders)
        ]

    def _get_engine(self) -> tuple[Any, frozenset[str]]:
        if self._engine is not None:
            return self._engine, self._supported_entities
        with self._lock:
            if self._engine is not None:
                return self._engine, self._supported_entities
            engine, supported = self._build_engine()
            self._engine = engine
            self._supported_entities = supported
            logger.info("presidio analyzer loaded model=%s", self._model_name)
            return engine, supported

    def _build_engine(self) -> tuple[Any, frozenset[str]]:
        try:
            from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
            from presidio_analyzer.nlp_engine import NlpEngineProvider
        except Exception as exc:
            raise PiiAnalyzerUnavailable("Presidio is not installed") from exc

        configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": LANGUAGE, "model_name": self._model_name}],
        }
        try:
            nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
            registry = RecognizerRegistry(supported_languages=[LANGUAGE])
            registry.load_predefined_recognizers(nlp_engine=nlp_engine, languages=[LANGUAGE])
        except Exception as exc:
            raise PiiAnalyzerUnavailable(
                "Presidio NLP model is unavailable; install the configured spaCy model"
            ) from exc

        for recognizer in build_custom_recognizers():
            registry.add_recognizer(recognizer)

        supported = frozenset(
            entity
            for recognizer in registry.recognizers
            for entity in recognizer.supported_entities
            if entity in ALLOWED_ENTITIES
        )
        if not supported:
            raise PiiAnalyzerUnavailable("Presidio has no usable recognizers")
        return (
            AnalyzerEngine(
                nlp_engine=nlp_engine,
                registry=registry,
                supported_languages=[LANGUAGE],
            ),
            supported,
        )
