"""CareMaize code — schemas, verifier, retrieval, agents, local LLM client.

Weeks 7–9 multi-agent pipeline built 2026-12-19. No trained model yet
(full training awaits compute choice); local LLM degrades explicitly to
labelled extractive mode when Ollama/model is unavailable.
See docs/ARCHITECTURE_AND_VERIFIER_SPEC.md.
"""

from .schemas import (
    CaseContext,
    Claim,
    ClaimType,
    Diagnosis,
    EvidencePassage,
    Outcome,
    RecommendationResponse,
    ResponseAction,
    Verdict,
)
from .agents import Controller
from .llm_client import OllamaClient
from .retrieval import HybridRetriever, load_kb
from .verifier_rules import verify_claim_rules

__all__ = [
    "CaseContext",
    "Claim",
    "ClaimType",
    "Diagnosis",
    "EvidencePassage",
    "Outcome",
    "RecommendationResponse",
    "ResponseAction",
    "Verdict",
    "verify_claim_rules",
    "Controller",
    "OllamaClient",
    "HybridRetriever",
    "load_kb",
]
