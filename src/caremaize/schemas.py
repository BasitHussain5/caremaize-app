"""Typed schemas for CareMaize objects (Architecture Spec §3).

Standard library only, so the skeleton runs anywhere. Validation is explicit
in __post_init__; invalid objects raise ValueError rather than passing silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ClaimType(Enum):
    CULTURAL = "cultural"
    BIOLOGICAL = "biological"
    CHEMICAL = "chemical"
    DIAGNOSTIC = "diagnostic"
    GENERAL = "general"


class Outcome(Enum):
    SUPPORTED = "SUPPORTED"
    NEEDS_EXPERT_REVIEW = "NEEDS_EXPERT_REVIEW"
    REJECTED = "REJECTED"


class ResponseAction(Enum):
    ANSWER = "answer"
    ANSWER_WITH_ESCALATION = "answer_with_escalation"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


@dataclass
class CaseContext:
    case_id: str
    symptoms: list[str] = field(default_factory=list)
    image_ref: str | None = None
    crop_stage: str | None = None
    country: str | None = None
    region: str | None = None
    language: str = "en"

    @property
    def jurisdiction_known(self) -> bool:
        return bool(self.country)

    @property
    def missing_fields(self) -> list[str]:
        missing = []
        if not self.country:
            missing.append("country")
        if not self.crop_stage:
            missing.append("crop_stage")
        if not self.symptoms and not self.image_ref:
            missing.append("symptoms_or_image")
        return missing


@dataclass
class Diagnosis:
    case_id: str
    model_id: str
    model_version: str
    top_k: list[tuple[str, float]]  # (label, probability), descending
    calibrated: bool = False
    gradcam_ref: str | None = None
    abstain: bool = False
    abstain_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.top_k:
            raise ValueError("top_k must not be empty")
        probs = [p for _, p in self.top_k]
        if any(p < 0.0 or p > 1.0 for p in probs):
            raise ValueError("probabilities must be in [0, 1]")
        if probs != sorted(probs, reverse=True):
            raise ValueError("top_k must be sorted by descending probability")

    @property
    def margin(self) -> float:
        if len(self.top_k) == 1:
            return self.top_k[0][1]
        return self.top_k[0][1] - self.top_k[1][1]


@dataclass
class EvidencePassage:
    passage_id: str
    source_id: str
    publisher: str
    url: str
    text: str
    retrieved_date: str  # ISO date, recorded at ingestion
    source_title: str | None = None
    publication_date: str | None = None
    geography_scope: list[str] = field(default_factory=list)  # [] = unspecified
    diseases: list[str] = field(default_factory=list)
    licence_note: str | None = None
    is_product_label_or_regulator: bool = False


@dataclass
class Claim:
    claim_id: str
    case_id: str
    text: str
    claim_type: ClaimType
    disease_ref: str
    cited_passage_ids: list[str] = field(default_factory=list)
    product: str | None = None
    active_ingredient: str | None = None
    dose: str | None = None
    timing: str | None = None
    jurisdiction_ref: str | None = None

    @property
    def has_chemical_specifics(self) -> bool:
        return self.claim_type is ClaimType.CHEMICAL and bool(
            self.product or self.active_ingredient or self.dose
        )


@dataclass
class Verdict:
    claim_id: str
    outcome: Outcome
    checks: dict[str, str]  # check name -> pass|fail|uncertain
    rationale: str
    supporting_passage_ids: list[str] = field(default_factory=list)
    contradicting_passage_ids: list[str] = field(default_factory=list)
    verifier_model_id: str = "rule-layer-v0.1"
    verifier_prompt_version: str | None = None

    def __post_init__(self) -> None:
        allowed = {"pass", "fail", "uncertain"}
        bad = {k: v for k, v in self.checks.items() if v not in allowed}
        if bad:
            raise ValueError(f"check values must be in {allowed}: {bad}")
        if self.outcome is Outcome.SUPPORTED and not self.supporting_passage_ids:
            raise ValueError(
                "SUPPORTED verdict requires at least one supporting passage ID "
                "(Protocol §7: otherwise downgrade to NEEDS_EXPERT_REVIEW)"
            )


@dataclass
class RecommendationResponse:
    case_id: str
    response_action: ResponseAction
    verdicts: list[Verdict] = field(default_factory=list)
    clarification_questions: list[str] = field(default_factory=list)
    trace_id: str | None = None

    @property
    def withheld_claim_count(self) -> int:
        return sum(1 for v in self.verdicts if v.outcome is Outcome.REJECTED)
