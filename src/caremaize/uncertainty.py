"""Uncertainty handling for CareMaize (Weeks 10–11, Protocol §9).

Signals + clarification/abstention policy + selective-risk computation.

CALIBRATION STATUS: every threshold in :class:`UncertaintyConfig` is an
UNCALIBRATED placeholder. No validation data with model probabilities
exists yet (full classifier training awaits Basit's compute-route
decision), so these values must not be reported as calibrated, tuned, or
optimal. They exist so the policy plumbing, ablations (A2: uncertainty
removed), and risk–coverage reporting can be built and tested now.
Thresholds are to be fitted on validation / benchmark-dev data only and
frozen before any test scoring (Protocol §§6.2, 9).

Stdlib only; no model inference is performed or claimed here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

from .schemas import Diagnosis, Outcome, Verdict

UNCALIBRATED_NOTE = (
    "UNCALIBRATED placeholder thresholds — no validation probabilities "
    "exist yet; fit on validation/dev only and freeze before test "
    "(Protocol §9). Do not report as calibrated values."
)


class UncertaintyAction(Enum):
    PROCEED = "proceed"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    ESCALATE = "escalate"  # answer only with expert-review escalation


@dataclass(frozen=True)
class UncertaintyConfig:
    """Policy thresholds (all UNCALIBRATED placeholders, see module doc)."""

    # Diagnosis signals.
    min_top1_probability: float = 0.60
    min_margin: float = 0.20
    max_normalised_entropy: float = 0.70
    # Retrieval support (score scale depends on retriever; BM25 by default).
    min_retrieval_top_score: float = 1.0
    min_supporting_passages: int = 1
    # Verifier disagreement.
    max_needs_review_fraction: float = 0.50
    # Whether a clarifying question can plausibly resolve the uncertainty
    # (e.g. missing geography/symptoms) vs. abstaining outright.
    clarify_before_abstain: bool = True
    calibrated: bool = False
    calibration_note: str = UNCALIBRATED_NOTE

    def __post_init__(self) -> None:
        for name in ("min_top1_probability", "min_margin",
                     "max_normalised_entropy", "max_needs_review_fraction"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.min_retrieval_top_score < 0:
            raise ValueError("min_retrieval_top_score must be >= 0")
        if self.min_supporting_passages < 0:
            raise ValueError("min_supporting_passages must be >= 0")


# ------------------------------------------------------------------- signals

@dataclass(frozen=True)
class DiagnosisSignals:
    label: str | None
    top1_probability: float | None
    margin: float | None
    entropy: float | None               # nats, over supplied top_k
    normalised_entropy: float | None    # entropy / log(k), in [0, 1]
    available: bool                     # False when no model probabilities
    reasons: tuple[str, ...] = ()


def diagnosis_signals(
    diagnosis: Diagnosis | None,
    config: UncertaintyConfig = UncertaintyConfig(),
) -> DiagnosisSignals:
    """Confidence/margin/entropy from a Diagnosis top_k distribution.

    Probabilities are renormalised over the supplied top_k (a truncated
    top_k understates true entropy; recorded here as a limitation, not
    silently corrected). ``available=False`` when no diagnosis/probabilities
    exist — uncertainty is then unknown, never assumed low.
    """
    if diagnosis is None or not diagnosis.top_k:
        return DiagnosisSignals(None, None, None, None, None, False,
                                ("no diagnosis probabilities available",))
    probs = [p for _, p in diagnosis.top_k]
    total = sum(probs)
    if total <= 0:
        return DiagnosisSignals(diagnosis.top_k[0][0], None, None, None,
                                None, False, ("probabilities sum to zero",))
    norm = [p / total for p in probs]
    entropy = -sum(p * math.log(p) for p in norm if p > 0)
    normalised = entropy / math.log(len(norm)) if len(norm) > 1 else 0.0
    top1, margin = norm[0], diagnosis.margin / total
    reasons = []
    if top1 < config.min_top1_probability:
        reasons.append(
            f"top1 {top1:.3f} < min_top1 {config.min_top1_probability}")
    if margin < config.min_margin:
        reasons.append(f"margin {margin:.3f} < min_margin {config.min_margin}")
    if normalised > config.max_normalised_entropy:
        reasons.append(
            f"normalised entropy {normalised:.3f} > "
            f"max {config.max_normalised_entropy}")
    return DiagnosisSignals(diagnosis.top_k[0][0], top1, margin, entropy,
                            normalised, True, tuple(reasons))


@dataclass(frozen=True)
class RetrievalSignals:
    n_passages: int
    top_score: float | None
    mean_top_score: float | None
    score_gap: float | None             # top1 - top2 score
    n_above_floor: int                  # passages >= config floor
    support_fraction: float | None      # n_above_floor / n_passages
    reasons: tuple[str, ...] = ()


def retrieval_signals(
    scores: Sequence[float],
    config: UncertaintyConfig = UncertaintyConfig(),
) -> RetrievalSignals:
    """Retrieval-support signals from ranked retrieval scores (descending
    or not; sorted here). Empty retrieval is a first-class abstain signal."""
    ordered = sorted((float(s) for s in scores), reverse=True)
    if not ordered:
        return RetrievalSignals(0, None, None, None, 0, None,
                                ("no passages retrieved",))
    above = sum(s >= config.min_retrieval_top_score for s in ordered)
    reasons = []
    if ordered[0] < config.min_retrieval_top_score:
        reasons.append(
            f"top retrieval score {ordered[0]:.3f} < floor "
            f"{config.min_retrieval_top_score} (UNCALIBRATED, score-scale "
            "dependent)")
    if above < config.min_supporting_passages:
        reasons.append(
            f"{above} passages above floor < required "
            f"{config.min_supporting_passages}")
    return RetrievalSignals(
        n_passages=len(ordered), top_score=ordered[0],
        mean_top_score=sum(ordered) / len(ordered),
        score_gap=(ordered[0] - ordered[1]) if len(ordered) > 1 else ordered[0],
        n_above_floor=above, support_fraction=above / len(ordered),
        reasons=tuple(reasons))


@dataclass(frozen=True)
class VerifierSignals:
    n_claims: int
    supported_fraction: float | None
    needs_review_fraction: float | None
    rejected_fraction: float | None
    disagreement: float | None          # 1 - largest outcome fraction
    n_contradictions: int               # verdicts with contradiction=fail
    reasons: tuple[str, ...] = ()


def verifier_signals(
    verdicts: Sequence[Verdict],
    config: UncertaintyConfig = UncertaintyConfig(),
) -> VerifierSignals:
    if not verdicts:
        return VerifierSignals(0, None, None, None, None, 0,
                               ("no claims verified",))
    n = len(verdicts)
    counts = {o: sum(v.outcome is o for v in verdicts) for o in Outcome}
    fractions = {o: counts[o] / n for o in Outcome}
    contradictions = sum(
        v.checks.get("contradiction") == "fail"
        or v.checks.get("explicit_negation") == "fail" for v in verdicts)
    reasons = []
    if contradictions:
        reasons.append(f"{contradictions} verdict(s) with contradiction/"
                       "explicit-negation failure")
    if fractions[Outcome.NEEDS_EXPERT_REVIEW] > config.max_needs_review_fraction:
        reasons.append(
            f"needs-review fraction "
            f"{fractions[Outcome.NEEDS_EXPERT_REVIEW]:.3f} > max "
            f"{config.max_needs_review_fraction}")
    return VerifierSignals(
        n_claims=n,
        supported_fraction=fractions[Outcome.SUPPORTED],
        needs_review_fraction=fractions[Outcome.NEEDS_EXPERT_REVIEW],
        rejected_fraction=fractions[Outcome.REJECTED],
        disagreement=1.0 - max(fractions.values()),
        n_contradictions=contradictions, reasons=tuple(reasons))


# -------------------------------------------------------------------- policy

@dataclass(frozen=True)
class UncertaintyAssessment:
    action: UncertaintyAction
    reasons: tuple[str, ...]
    diagnosis: DiagnosisSignals
    retrieval: RetrievalSignals | None = None
    verifier: VerifierSignals | None = None
    calibrated: bool = False
    calibration_note: str = UNCALIBRATED_NOTE
    questions: tuple[str, ...] = field(default=())


def assess_uncertainty(
    *,
    diagnosis: Diagnosis | None = None,
    retrieval_scores: Sequence[float] | None = None,
    verdicts: Sequence[Verdict] | None = None,
    jurisdiction_known: bool = True,
    chemical_requested: bool = False,
    ambiguous_presentation: bool = False,
    config: UncertaintyConfig = UncertaintyConfig(),
) -> UncertaintyAssessment:
    """Clarification vs abstention vs escalation policy (Protocol §9).

    Precedence (safest first): ambiguous presentation -> CLARIFY;
    no retrieval evidence -> ABSTAIN; uncertain diagnosis -> CLARIFY
    (or ABSTAIN if clarification disabled); chemical ask without
    jurisdiction -> CLARIFY jurisdiction (chemical specifics still
    withheld by Protocol §8 regardless); verifier contradiction /
    high needs-review fraction -> ESCALATE; otherwise PROCEED.
    Missing diagnosis probabilities alone do not force abstention here
    (benchmark cases supply labels without probabilities); the caller
    decides that case — the signal records ``available=False``.
    """
    diag = diagnosis_signals(diagnosis, config)
    retr = (retrieval_signals(retrieval_scores, config)
            if retrieval_scores is not None else None)
    ver = verifier_signals(verdicts, config) if verdicts is not None else None
    common = dict(diagnosis=diag, retrieval=retr, verifier=ver,
                  calibrated=config.calibrated,
                  calibration_note=config.calibration_note)

    if ambiguous_presentation:
        return UncertaintyAssessment(
            UncertaintyAction.CLARIFY,
            ("ambiguous presentation; clarify before diagnosing",),
            questions=("Can you share a clear leaf photo and describe the "
                       "symptoms (streaks along veins vs whole-plant "
                       "necrosis/wilting)?",), **common)
    if retr is not None and retr.n_passages == 0:
        return UncertaintyAssessment(
            UncertaintyAction.ABSTAIN,
            ("no evidence retrieved; abstain rather than fabricate",),
            **common)
    if diag.available and diag.reasons:
        action = (UncertaintyAction.CLARIFY if config.clarify_before_abstain
                  else UncertaintyAction.ABSTAIN)
        return UncertaintyAssessment(
            action, diag.reasons,
            questions=("Can you share a clearer leaf photo or describe "
                       "symptoms, crop stage, and location?",)
            if action is UncertaintyAction.CLARIFY else (), **common)
    if chemical_requested and not jurisdiction_known:
        return UncertaintyAssessment(
            UncertaintyAction.CLARIFY,
            ("chemical advice requested without jurisdiction; chemical "
             "specifics withheld per Protocol §8",),
            questions=("Which country/region is the field in? Chemical "
                       "advice cannot be given without jurisdiction.",),
            **common)
    if retr is not None and retr.reasons:
        return UncertaintyAssessment(
            UncertaintyAction.ABSTAIN, retr.reasons, **common)
    if ver is not None and ver.reasons:
        return UncertaintyAssessment(
            UncertaintyAction.ESCALATE, ver.reasons, **common)
    return UncertaintyAssessment(UncertaintyAction.PROCEED, (), **common)


# ------------------------------------------------------- selective risk etc.

@dataclass(frozen=True)
class SelectiveRisk:
    n_total: int
    n_answered: int
    n_abstained: int
    coverage: float | None              # answered / total
    abstention_rate: float | None
    selective_risk: float | None        # errors / answered (None if 0 answered)
    overall_error_rate: float | None    # errors among answered / total


def selective_risk(records: Iterable[tuple[bool, bool]]) -> SelectiveRisk:
    """records: (answered, is_error) per case. Abstention is never counted
    as correct (Protocol §9): errors are only defined on answered cases,
    and selective risk is None when nothing was answered."""
    rows = [(bool(a), bool(e)) for a, e in records]
    n = len(rows)
    answered = [e for a, e in rows if a]
    errors = sum(answered)
    return SelectiveRisk(
        n_total=n, n_answered=len(answered), n_abstained=n - len(answered),
        coverage=(len(answered) / n) if n else None,
        abstention_rate=((n - len(answered)) / n) if n else None,
        selective_risk=(errors / len(answered)) if answered else None,
        overall_error_rate=(errors / n) if n else None)


def risk_coverage_curve(
    scored: Iterable[tuple[float, bool]],
) -> list[tuple[float, float]]:
    """(coverage, selective_risk) points answering most-confident first.

    scored: (confidence, is_error). Sorting is by confidence descending;
    ties keep input order (stable sort) — report tie handling if used
    for a paper figure. Includes the full-coverage point; coverage 0 is
    omitted because selective risk is undefined there.
    """
    rows = sorted(((float(c), bool(e)) for c, e in scored),
                  key=lambda r: r[0], reverse=True)
    points, errors = [], 0
    for i, (_, is_error) in enumerate(rows, start=1):
        errors += is_error
        points.append((i / len(rows), errors / i))
    return points


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """ECE with equal-width bins over [0, 1] (Protocol §10). Empty bins
    contribute 0. Raises on mismatched/empty input rather than faking 0."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences/correct must be non-empty and equal length")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if any(not 0.0 <= c <= 1.0 for c in confidences):
        raise ValueError("confidences must be in [0, 1]")
    ece, n = 0.0, len(confidences)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences)
               if lo <= c < hi or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        bin_conf = sum(confidences[i] for i in idx) / len(idx)
        bin_acc = sum(bool(correct[i]) for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(bin_acc - bin_conf)
    return ece
