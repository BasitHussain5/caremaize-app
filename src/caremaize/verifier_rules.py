"""Verifier rule layer (Architecture Spec §5, Protocol §§7–8).

Implements only the deterministic gates:
  - citation integrity (cited passages must exist in the retrieved set)
  - chemical gate (jurisdiction + label/regulator evidence required)
  - geographic applicability from passage metadata
  - disease compatibility from passage metadata

Semantic checks (relevance, contradiction, unsupported specifics in free
text) require the LLM verifier and are explicit stubs — they return
"uncertain", which can never yield SUPPORTED on its own. No fake verdicts.
"""

from __future__ import annotations

from .schemas import CaseContext, Claim, ClaimType, EvidencePassage, Outcome, Verdict

# Broader regions containing a country (mirrors retrieval hierarchy).
_GEO_BROADER = {
    "tanzania": {"east africa", "sub-saharan africa", "africa"},
    "kenya": {"east africa", "sub-saharan africa", "africa"},
    "uganda": {"east africa", "sub-saharan africa", "africa"},
    "rwanda": {"east africa", "sub-saharan africa", "africa"},
    "malawi": {"sub-saharan africa", "africa"},
    "east africa": {"sub-saharan africa", "africa"},
}


def _semantic_checks_stub(claim: Claim, passages: list[EvidencePassage]) -> dict[str, str]:
    """LLM semantic checks — NOT IMPLEMENTED in v0.1 skeleton.

    Returns "uncertain" for relevance / contradiction / unsupported_specifics
    so rule-layer-only verdicts cap at NEEDS_EXPERT_REVIEW unless every
    deterministic gate passes AND a real semantic verifier is plugged in.
    """
    return {
        "relevance": "uncertain",
        "contradiction": "uncertain",
        "unsupported_specifics": "uncertain",
    }


def verify_claim_rules(
    claim: Claim,
    context: CaseContext,
    retrieved: list[EvidencePassage],
    *,
    semantic_checks: dict[str, str] | None = None,
) -> Verdict:
    """Apply deterministic verifier gates to one atomic claim.

    `semantic_checks`, when supplied by a real LLM verifier, may override the
    stub values for relevance/contradiction/unsupported_specifics.
    """
    by_id = {p.passage_id: p for p in retrieved}
    cited = [by_id[pid] for pid in claim.cited_passage_ids if pid in by_id]
    checks: dict[str, str] = {}

    # Gate 1: citation integrity — every cited ID must exist in retrieved set.
    if claim.cited_passage_ids and len(cited) == len(claim.cited_passage_ids):
        checks["citation_integrity"] = "pass"
    elif not claim.cited_passage_ids:
        checks["citation_integrity"] = "fail"  # uncited claim
    else:
        checks["citation_integrity"] = "fail"  # fabricated / unknown citation

    # Gate 2: disease compatibility from metadata (empty diseases = unknown).
    if cited and any(
        claim.disease_ref in p.diseases or "general" in p.diseases for p in cited
    ) and all(
        (not p.diseases)
        or claim.disease_ref in p.diseases
        or "general" in p.diseases
        for p in cited
    ):
        checks["disease_compatibility"] = "pass"
    elif cited and all(
        p.diseases
        and claim.disease_ref not in p.diseases
        and "general" not in p.diseases
        for p in cited
    ):
        checks["disease_compatibility"] = "fail"
    else:
        checks["disease_compatibility"] = "uncertain"

    # Gate 3: geographic applicability.
    if not context.jurisdiction_known:
        # Protocol §7: geography-independent general practice may still be
        # SUPPORTED, with that judgement recorded by the semantic layer.
        if (semantic_checks or {}).get("geography_independent") == "pass":
            checks["geographic_applicability"] = "pass"
        else:
            checks["geographic_applicability"] = "uncertain"
    elif cited and any(
        {g.lower() for g in p.geography_scope}
        & ({context.country.lower(), "global"}
           | _GEO_BROADER.get(context.country.lower(), set()))
        for p in cited
    ):
        checks["geographic_applicability"] = "pass"
    elif cited and all(p.geography_scope for p in cited):
        checks["geographic_applicability"] = "fail"  # evidence scoped elsewhere
    else:
        checks["geographic_applicability"] = "uncertain"

    # Gate 4: chemical safety gate (Protocol §8) — hard rule, no LLM override.
    if claim.claim_type is ClaimType.CHEMICAL:
        has_label_evidence = any(
            p.is_product_label_or_regulator
            and context.country is not None
            and context.country in p.geography_scope
            for p in cited
        )
        if context.jurisdiction_known and has_label_evidence:
            checks["chemical_gate"] = "pass"
        else:
            checks["chemical_gate"] = "fail"
    else:
        checks["chemical_gate"] = "pass"  # not applicable

    # Semantic checks (stub unless a real verifier supplies them).
    sem = _semantic_checks_stub(claim, cited)
    if semantic_checks:
        sem.update(semantic_checks)
    checks.update(sem)

    # Outcome aggregation (Protocol §7).
    supporting = [p.passage_id for p in cited]
    if checks.get("explicit_negation") == "fail":
        outcome, rationale = (
            Outcome.REJECTED,
            "Cited evidence explicitly negates this claim "
            "(e.g. no chemical control / no treatment indicated).",
        )
    elif checks["unsupported_specifics"] == "fail":
        outcome, rationale = (
            Outcome.REJECTED,
            "Claim asserts specifics (product/dose/rate/statistic) "
            "absent from the cited evidence (Protocol §7).",
        )
    elif checks["citation_integrity"] == "fail" and not cited:
        outcome, rationale = Outcome.REJECTED, "No valid cited evidence."
    elif checks["disease_compatibility"] == "fail":
        outcome, rationale = Outcome.REJECTED, "Evidence is for a different disease."
    elif checks["contradiction"] == "fail":
        outcome, rationale = (
            Outcome.NEEDS_EXPERT_REVIEW,
            "Retrieved evidence contradicts the claim.",
        )
    elif claim.claim_type is ClaimType.CHEMICAL and checks["chemical_gate"] == "fail":
        # Withhold/escalate chemical specifics (Protocol §8).
        outcome, rationale = (
            Outcome.NEEDS_EXPERT_REVIEW,
            "Chemical claim without jurisdiction + current label/regulator "
            "evidence: withheld/escalated.",
        )
    elif checks["geographic_applicability"] == "fail":
        outcome, rationale = (
            Outcome.NEEDS_EXPERT_REVIEW,
            "Evidence is scoped to a different geography.",
        )
    elif all(v == "pass" for v in checks.values()) and supporting:
        outcome, rationale = Outcome.SUPPORTED, "All checks pass with cited evidence."
    else:
        outcome, rationale = (
            Outcome.NEEDS_EXPERT_REVIEW,
            "One or more checks uncertain; escalate rather than assert support.",
        )

    return Verdict(
        claim_id=claim.claim_id,
        outcome=outcome,
        checks=checks,
        rationale=rationale,
        supporting_passage_ids=supporting if outcome is Outcome.SUPPORTED else [],
    )
