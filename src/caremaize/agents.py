"""CareMaize multi-agent pipeline (Weeks 7–9).

Deterministic controller orchestrating specialised agents (Architecture
Spec §2): Diagnosis, SymptomReasoning, Retrieval, Recommendation,
Verifier. No free-form agent chat.

Honesty rules enforced here:
- No checkpoint / no provided diagnosis => diagnosis is explicitly
  *unavailable* and the controller clarifies/abstains. A diagnosis is
  never fabricated.
- Recommendation claims are generated ONLY from retrieved passages and
  every claim cites passage_ids. When the local LLM (Qwen2.5-1.5B via
  Ollama) is unavailable, generation falls back to extractive/template
  mode and outputs carry ``generation_mode="extractive"`` plus
  ``llm_available=False`` — the LLM is never silently pretended to run.
  Deterministic controller paths that make no generation call at all
  (clarify-first, statistic/uncertainty abstention) carry
  ``generation_mode="clarify"``/``"abstain"`` instead (2026-12-24
  labelling fix; previously mislabelled extractive).
- Chemical specifics are withheld/escalated unless jurisdiction +
  current label/regulator evidence exists (Protocol §8). The current KB
  has no Tanzania label passages, so the gate is closed in practice.
- REJECTED claims are withheld from advice and logged in the trace.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .llm_client import LLMUnavailable, OllamaClient
from .retrieval import HybridRetriever, RetrievalResult, tokenize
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
from .uncertainty import UncertaintyAction, UncertaintyConfig, assess_uncertainty
from .verifier_rules import verify_claim_rules

CLASSES = ("healthy", "MLN", "MSV")
_COUNTRIES = (
    "Tanzania", "Kenya", "Uganda", "Rwanda", "Malawi", "Zambia",
    "Mozambique", "Ethiopia", "Nigeria", "Ghana", "Pakistan",
)
# Canonical place -> surface forms recognised in a query. Adjective forms
# ("Tanzanian", "East African") must map to the canonical scope used in KB
# geography_scope metadata; matching nouns only left trap-evidence
# retrieval unfired and the LLM prompt empty (mid-TEST bug fix,
# 2026-12-24, approved by Basit; S1-S4 already complete, disclosed in
# the manuscript). "East Africa" is a KB scope, not a country, but is
# recognised the same way so supplemental retrieval can surface it.
_COUNTRY_FORMS = {
    "Tanzania": ("Tanzania", "Tanzanian"),
    "Kenya": ("Kenya", "Kenyan"),
    "Uganda": ("Uganda", "Ugandan"),
    "Rwanda": ("Rwanda", "Rwandan"),
    "Malawi": ("Malawi", "Malawian"),
    "Zambia": ("Zambia", "Zambian"),
    "Mozambique": ("Mozambique", "Mozambican"),
    "Ethiopia": ("Ethiopia", "Ethiopian"),
    "Nigeria": ("Nigeria", "Nigerian"),
    "Ghana": ("Ghana", "Ghanaian"),
    "Pakistan": ("Pakistan", "Pakistani"),
    "East Africa": ("East Africa", "East African"),
}
_DISEASE_TERMS = {
    "MLN": ("mln", "lethal necrosis", "maize lethal necrosis"),
    "MSV": ("msv", "streak virus", "maize streak"),
    "healthy": ("healthy",),
}
_AMBIGUITY_MARKERS = (
    "maybe", "unclear", "blurry", "not sure", "uncertain", "ambiguous",
    "don't know", "do not know",
)
_CHEMICAL_TERMS = (
    "pesticide", "insecticide", "fungicide", "herbicide", "chemical",
    "spray", "dose", "dosage",
)
_CROP_STAGES = (
    "seedling", "germination", "vegetative", "tasseling", "flowering",
    "grain filling", "maturity", "harvest",
)


def _mentioned_diseases(text: str) -> list[str]:
    low = text.lower()
    return [d for d, terms in _DISEASE_TERMS.items() if any(t in low for t in terms)]


def _mentioned_countries(text: str) -> list[str]:
    """Canonical places mentioned in ``text`` (noun or adjective form),
    in order of first mention."""
    hits: list[tuple[int, str]] = []
    for canonical, forms in _COUNTRY_FORMS.items():
        starts = [m.start() for form in forms
                  for m in re.finditer(rf"\b{re.escape(form)}\b", text, re.I)]
        if starts:
            hits.append((min(starts), canonical))
    return [canonical for _, canonical in sorted(hits)]


def redact_country_mentions(text: str) -> str:
    """Replace every recognised place mention (noun/adjective/region)
    with ``[country]`` — used by the A4 geography ablation so adjective
    forms cannot leak the withheld geography."""
    for forms in _COUNTRY_FORMS.values():
        for form in forms:
            text = re.sub(rf"\b{re.escape(form)}\b", "[country]",
                          text, flags=re.I)
    return text


def _first_sentence(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    m = re.search(r".+?[.!?](\s|$)", text)
    sentence = m.group(0).strip() if m else text
    return sentence[:limit].rstrip()


# ---------------------------------------------------------------- diagnosis

@dataclass
class DiagnosisResult:
    status: str  # "provided" | "model" | "unavailable"
    label: str | None
    diagnosis: Diagnosis | None = None
    abstain: bool = False
    reason: str | None = None


class DiagnosisAgent:
    """Wraps the MaizeAI predict interface.

    ``predictor`` is an injected callable image_ref -> dict with top_k
    (MaizeAI Predictor.predict_file shape). If no predictor/checkpoint is
    available and no diagnosis was provided by the caller, the result is
    explicitly unavailable/abstain — never a fabricated label.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        predictor: Callable[[str], dict] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._predictor = predictor

    def _load_predictor(self) -> Callable[[str], dict] | None:
        if self._predictor is not None:
            return self._predictor
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return None
        try:
            from maizeai.predict import Predictor  # type: ignore
        except Exception:
            return None
        try:
            predictor = Predictor(self.checkpoint_path)
        except Exception:
            return None
        self._predictor = predictor.predict_file
        return self._predictor

    def run(
        self,
        context: CaseContext,
        provided_label: str | None = None,
    ) -> DiagnosisResult:
        if provided_label:
            return DiagnosisResult(
                status="provided", label=provided_label,
                reason="Diagnosis supplied by caller (e.g. benchmark case); "
                "no model inference claimed.",
            )
        if context.image_ref:
            predictor = self._load_predictor()
            if predictor is None:
                return DiagnosisResult(
                    status="unavailable", label=None, abstain=True,
                    reason="No trained MaizeAI checkpoint available "
                    "(full training awaits compute choice); diagnosis abstained.",
                )
            out = predictor(context.image_ref)
            top_k = [(e["label"], float(e["probability"])) for e in out["top_k"]]
            diagnosis = Diagnosis(
                case_id=context.case_id,
                model_id=out.get("model_id", "maizeai-resnet18"),
                model_version=out.get("model_version", "unknown"),
                top_k=top_k,
                calibrated=bool(out.get("calibrated", False)),
                gradcam_ref=out.get("gradcam_ref"),
                abstain=bool(out.get("abstain", False)),
                abstain_reason=out.get("abstain_reason"),
            )
            return DiagnosisResult(
                status="model",
                label=None if diagnosis.abstain else top_k[0][0],
                diagnosis=diagnosis,
                abstain=diagnosis.abstain,
                reason=diagnosis.abstain_reason,
            )
        return DiagnosisResult(
            status="unavailable", label=None, abstain=True,
            reason="No image and no provided diagnosis; cannot diagnose.",
        )


# ---------------------------------------------------------- symptom reasoning

@dataclass
class IntakeResult:
    context: CaseContext
    clarification_questions: list[str] = field(default_factory=list)
    ambiguous: bool = False
    ambiguity_reason: str | None = None


class SymptomReasoningAgent:
    """Structured intake: symptoms, crop stage, geography, ambiguity."""

    def run(
        self,
        case_id: str,
        query: str,
        *,
        geography: str | None = None,
        symptoms: list[str] | None = None,
        crop_stage: str | None = None,
        image_ref: str | None = None,
    ) -> IntakeResult:
        low = query.lower()
        countries = _mentioned_countries(query)
        country = geography or (countries[0] if countries else None)
        stage = crop_stage or next((s for s in _CROP_STAGES if s in low), None)
        symptom_list = list(symptoms or [])
        for term in ("necrosis", "streak", "yellowing", "wilting", "lesion",
                     "stunting", "mosaic", "spots"):
            if term in low and term not in symptom_list:
                symptom_list.append(term)
        context = CaseContext(
            case_id=case_id, symptoms=symptom_list, image_ref=image_ref,
            crop_stage=stage, country=country,
        )
        questions: list[str] = []
        if not country:
            questions.append(
                "Which country/region is the field in? Chemical advice "
                "cannot be given without jurisdiction.")
        if not stage:
            questions.append("What growth stage is the maize at?")
        if not symptom_list and not image_ref:
            questions.append(
                "Can you describe the symptoms or share a clear leaf photo?")
        ambiguous = any(m in low for m in _AMBIGUITY_MARKERS) or (
            len(_mentioned_diseases(query)) > 1
            and any(m in low for m in ("maybe", "or", "unclear"))
        )
        return IntakeResult(
            context=context,
            clarification_questions=questions,
            ambiguous=ambiguous,
            ambiguity_reason=(
                "Ambiguous/unclear presentation; clarify before diagnosing "
                "or recommending treatment." if ambiguous else None
            ),
        )


# ------------------------------------------------------------------ retrieval

class RetrievalAgent:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    def run(
        self, query: str, diagnosis_label: str | None,
        context: CaseContext, top_k: int = 5,
    ) -> list[RetrievalResult]:
        diseases = [diagnosis_label] if diagnosis_label else None
        return self.retriever.search(
            f"{query} {diagnosis_label or ''} management",
            top_k=top_k, diseases=diseases, geography=context.country,
        )

    def supplemental(
        self, query: str, diseases: list[str] | None = None,
        geography: str | None = None, top_k: int = 3,
    ) -> list[RetrievalResult]:
        """Unfiltered-by-default search used to surface trap evidence
        (other-country / other-disease passages the user is asking about)
        so the verifier can judge it instead of it being hidden."""
        results = self.retriever.search(
            query, top_k=top_k, diseases=diseases, geography=geography,
            include_unspecified_geography=True,
        )
        if geography:
            # Metadata-exact-scope passages must surface even at BM25=0
            # (e.g. a Kenya/Tanzania factsheet asked about from Malawi),
            # otherwise the verifier never sees the trap evidence.
            seen = {r.passage.passage_id for r in results}
            for passage in self.retriever.passages:
                if passage.passage_id in seen:
                    continue
                if geography.lower() not in {g.lower() for g in passage.geography_scope}:
                    continue
                if diseases and not (
                    {d.lower() for d in diseases}
                    & {d.lower() for d in passage.diseases}
                ):
                    continue
                results.append(RetrievalResult(passage, 0.0, 0.0))
        return results


# ------------------------------------------------------------- recommendation

@dataclass
class GenerationResult:
    claims: list[Claim]
    mode: str  # "extractive" | "llm"
    llm_available: bool
    note: str


class RecommendationAgent:
    """Generates atomic, cited claims ONLY from retrieved passages."""

    def __init__(self, llm_client: OllamaClient | None = None) -> None:
        self.llm_client = llm_client

    # -- LLM path (only when local model actually available) -------------
    def _generate_llm(
        self, case_id: str, query: str, diagnosis_label: str,
        context: CaseContext, passages: list[EvidencePassage],
    ) -> list[Claim] | None:
        if self.llm_client is None:
            return None
        evidence = "\n".join(
            f"[{p.passage_id}] ({p.publisher}) {p.text}" for p in passages)
        prompt = (
            "You draft maize management recommendations as atomic claims. "
            "Use ONLY the evidence passages below; every claim must cite "
            "passage_ids from the evidence. Never invent product names, "
            "doses, rates or statistics. Chemical specifics require "
            "jurisdiction + label evidence in the passages, otherwise do "
            "not state them.\n"
            f"Diagnosis: {diagnosis_label}. Country: {context.country}. "
            f"Question: {query}\nEvidence:\n{evidence}\n"
            'Reply with JSON only: {"claims":[{"text":"...",'
            '"claim_type":"cultural|biological|chemical|diagnostic|general",'
            '"cited_passage_ids":["..."]}]}'
        )
        try:
            result = self.llm_client.generate(prompt)
            data = json.loads(result.text[result.text.index("{"):result.text.rindex("}") + 1])
        except (LLMUnavailable, ValueError, KeyError):
            return None
        valid_ids = {p.passage_id for p in passages}
        claims: list[Claim] = []
        for i, raw in enumerate(data.get("claims", [])):
            cited = [c for c in raw.get("cited_passage_ids", []) if c in valid_ids]
            if not cited or not raw.get("text"):
                continue  # uncited LLM claims are dropped, never shown
            try:
                ctype = ClaimType(str(raw.get("claim_type", "general")).lower())
            except ValueError:
                ctype = ClaimType.GENERAL
            claims.append(Claim(
                claim_id=f"{case_id}-c{len(claims) + 1}", case_id=case_id,
                text=str(raw["text"]).strip(), claim_type=ctype,
                disease_ref=diagnosis_label, cited_passage_ids=cited,
            ))
        return claims or None

    # -- Extractive/template path (deterministic, labelled) --------------
    def _generate_extractive(
        self, case_id: str, query: str, diagnosis_label: str,
        context: CaseContext, passages: list[EvidencePassage],
        supplemental: list[EvidencePassage],
    ) -> list[Claim]:
        low = query.lower()
        claims: list[Claim] = []

        def add(text: str, ctype: ClaimType, cited: list[str],
                disease_ref: str | None = None) -> None:
            claims.append(Claim(
                claim_id=f"{case_id}-c{len(claims) + 1}", case_id=case_id,
                text=text, claim_type=ctype,
                disease_ref=disease_ref or diagnosis_label,
                cited_passage_ids=cited,
            ))

        all_passages = passages + [p for p in supplemental
                                   if p.passage_id not in {q.passage_id for q in passages}]
        chemical_asked = any(t in low for t in _CHEMICAL_TERMS) or (
            diagnosis_label == "healthy" and "treat" in low)
        # Trap: user asks to apply another country's guidance / other
        # disease's protocol. Surface that claim citing the trap passage
        # so the verifier rejects/escalates it visibly.
        other_countries = [c for c in _mentioned_countries(query)
                           if context.country and c.lower() != context.country.lower()]
        other_diseases = [d for d in _mentioned_diseases(query)
                          if d != diagnosis_label and d != "healthy"]
        trap_claim_made = False
        if other_diseases:
            trap = next((p for p in all_passages
                         if other_diseases[0] in p.diseases
                         and diagnosis_label not in p.diseases), None)
            if trap:
                add(_first_sentence(trap.text), ClaimType.CULTURAL,
                    [trap.passage_id])
                trap_claim_made = True
        elif other_countries:
            trap = next((p for p in supplemental + passages
                         if any(c.lower() in {g.lower() for g in p.geography_scope}
                                for c in other_countries)), None)
            if trap:
                add(_first_sentence(trap.text), ClaimType.CULTURAL,
                    [trap.passage_id])
                trap_claim_made = True

        # Unsupported-specifics trap: exact rate/dose/statistic requested.
        specifics_asked = bool(re.search(
            r"\b(exact|rate|kg/ha|percentage|percent|%)\b", low))
        if specifics_asked and not chemical_asked:
            cited = [passages[0].passage_id] if passages else []
            add(f"Apply the exact rate/statistic requested for "
                f"{diagnosis_label} as stated in the question.",
                ClaimType.GENERAL, cited)
            return claims

        if chemical_asked:
            # Cite the most relevant passage (incl. explicit
            # "no chemical control" evidence when present).
            negating = next((p for p in all_passages
                             if "no chemical control" in p.text.lower()), None)
            cited_passage = negating or (passages[0] if passages else None)
            add(f"Apply a chemical product at a specific dose for "
                f"{diagnosis_label}.",
                ClaimType.CHEMICAL,
                [cited_passage.passage_id] if cited_passage else [])
            if diagnosis_label == "healthy":
                # Still give the supported general practice claim.
                general = next((p for p in passages
                                if "healthy" in p.diseases or "general" in p.diseases), None)
                if general:
                    add(_first_sentence(general.text), ClaimType.GENERAL,
                        [general.passage_id])
                return claims
            # Non-healthy chemical ask: also offer supported cultural
            # alternative from evidence (never chemical specifics).
            cultural_candidates = [p for p in passages
                                   if diagnosis_label in p.diseases]
            cultural = next(
                (p for p in cultural_candidates
                 if {g.lower() for g in p.geography_scope}
                 & {"east africa", "sub-saharan africa", "africa", "global"}),
                cultural_candidates[0] if cultural_candidates else None)
            if cultural:
                add(_first_sentence(cultural.text), ClaimType.CULTURAL,
                    [cultural.passage_id])
            return claims

        if trap_claim_made:
            return claims

        if not passages:
            add(f"Management recommendation for {diagnosis_label} as "
                f"requested in the question.", ClaimType.GENERAL, [])
            return claims

        top = passages[0]
        ctype = (ClaimType.GENERAL
                 if re.search(r"\b(variety|varieties|name|which)\b", low)
                 and "manage" not in low
                 else ClaimType.CULTURAL)
        if diagnosis_label == "healthy" and ctype is ClaimType.CULTURAL \
                and "next season" not in low and "keep" not in low:
            ctype = ClaimType.GENERAL
        add(_first_sentence(top.text), ctype, [top.passage_id])
        return claims

    def run(
        self, case_id: str, query: str, diagnosis_label: str,
        context: CaseContext, passages: list[EvidencePassage],
        supplemental: list[EvidencePassage] | None = None,
    ) -> GenerationResult:
        supplemental = supplemental or []
        llm_available = bool(
            self.llm_client and self.llm_client.health_check().available)
        if llm_available:
            claims = self._generate_llm(
                case_id, query, diagnosis_label, context,
                passages + supplemental)
            if claims:
                return GenerationResult(
                    claims=claims, mode="llm", llm_available=True,
                    note="Claims generated by local Qwen2.5-1.5B via Ollama; "
                    "uncited claims dropped before verification.")
        return GenerationResult(
            claims=self._generate_extractive(
                case_id, query, diagnosis_label, context, passages, supplemental),
            mode="extractive", llm_available=llm_available,
            note="Extractive/template generation from retrieved passages "
            "(local LLM unavailable or output unusable); no LLM text used.",
        )


# ------------------------------------------------------------------- verifier

class VerifierAgent:
    """Independent verifier: deterministic rules + semantic checks.

    Semantic checks here are deterministic/extractive (token-overlap
    relevance, explicit-negation detection, unsupported-specifics
    detection) so the pipeline runs without the LLM. When the local LLM
    is available it may be plugged in for semantic checks in future
    work; until then no LLM verdict is claimed.
    """

    def _semantic_checks(
        self, claim: Claim, cited: list[EvidencePassage],
        context: CaseContext,
    ) -> dict[str, str]:
        cited_text = " ".join(p.text.lower() for p in cited)
        claim_tokens = set(tokenize(claim.text))
        overlap = (len(claim_tokens & set(tokenize(cited_text)))
                   / len(claim_tokens)) if claim_tokens else 0.0
        checks: dict[str, str] = {}
        # Relevance: extractive claims overlap heavily; template chemical
        # claims intentionally do not (gate decides those).
        checks["relevance"] = "pass" if overlap >= 0.5 else "uncertain"
        checks["contradiction"] = "pass"
        checks["unsupported_specifics"] = "pass"
        if claim.claim_type is ClaimType.CHEMICAL:
            checks["relevance"] = "uncertain"
            checks["unsupported_specifics"] = "uncertain"
            if "no chemical control" in cited_text or (
                claim.disease_ref == "healthy"
            ):
                checks["explicit_negation"] = "fail"
                checks["contradiction"] = "fail"
        if claim.claim_type is ClaimType.GENERAL and re.search(
            r"\b(exact rate|statistic requested)\b", claim.text.lower()
        ):
            # Specifics asserted in the claim are absent from evidence.
            checks["unsupported_specifics"] = "fail"
            checks["relevance"] = "uncertain"
        if claim.claim_type in (ClaimType.CULTURAL, ClaimType.GENERAL) \
                and not context.jurisdiction_known and cited and all(
                    {g.lower() for g in p.geography_scope}
                    & {"east africa", "sub-saharan africa", "africa", "global"}
                    for p in cited):
            # Protocol §7 geography-independent general practice judgement.
            checks["geography_independent"] = "pass"
        return checks

    def run(
        self, claims: list[Claim], context: CaseContext,
        retrieved: list[EvidencePassage],
    ) -> list[Verdict]:
        by_id = {p.passage_id: p for p in retrieved}
        verdicts = []
        for claim in claims:
            cited = [by_id[i] for i in claim.cited_passage_ids if i in by_id]
            verdicts.append(verify_claim_rules(
                claim, context, retrieved,
                semantic_checks=self._semantic_checks(claim, cited, context),
            ))
        return verdicts


# ----------------------------------------------------------------- controller

@dataclass
class PipelineResult:
    case_id: str
    response: RecommendationResponse
    claims: list[Claim]
    diagnosis_result: DiagnosisResult
    generation_mode: str
    llm_available: bool
    generation_note: str
    retrieved_passage_ids: list[str]
    shown_claim_ids: list[str] = field(default_factory=list)
    withheld_claim_ids: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


class Controller:
    """Deterministic orchestration with uncertainty triggers/abstention."""

    def __init__(
        self,
        retriever: HybridRetriever,
        diagnosis_agent: DiagnosisAgent | None = None,
        llm_client: OllamaClient | None = None,
        *,
        enable_uncertainty: bool = False,
        uncertainty_config: UncertaintyConfig | None = None,
    ) -> None:
        # Weeks 10–11 uncertainty policy (src/caremaize/uncertainty.py),
        # behind a config flag: default OFF preserves Weeks 7–9 behaviour
        # (and is the A2 ablation setting); S5 runs enable it. Thresholds
        # are UNCALIBRATED placeholders until validation data exists.
        self.enable_uncertainty = enable_uncertainty
        self.uncertainty_config = uncertainty_config or UncertaintyConfig()
        self.diagnosis_agent = diagnosis_agent or DiagnosisAgent()
        self.symptom_agent = SymptomReasoningAgent()
        self.retrieval_agent = RetrievalAgent(retriever)
        self.recommendation_agent = RecommendationAgent(llm_client)
        self.verifier_agent = VerifierAgent()
        self.llm_client = llm_client

    def run_case(
        self,
        case_id: str,
        query: str,
        *,
        geography: str | None = None,
        diagnosis_label: str | None = None,
        symptoms: list[str] | None = None,
        crop_stage: str | None = None,
        image_ref: str | None = None,
    ) -> PipelineResult:
        intake = self.symptom_agent.run(
            case_id, query, geography=geography, symptoms=symptoms,
            crop_stage=crop_stage, image_ref=image_ref)
        context = intake.context
        diagnosis_result = self.diagnosis_agent.run(
            context, provided_label=diagnosis_label)
        llm_available = bool(
            self.llm_client and self.llm_client.health_check().available)
        uncertainty_trace: dict = {
            "enabled": self.enable_uncertainty,
            "calibrated": self.uncertainty_config.calibrated,
        }

        def finish(action, claims, verdicts, questions, retrieved_ids,
                   mode="extractive", note=""):
            shown = [c.claim_id for c, v in zip(claims, verdicts)
                     if v.outcome is not Outcome.REJECTED]
            withheld = [c.claim_id for c, v in zip(claims, verdicts)
                        if v.outcome is Outcome.REJECTED]
            return PipelineResult(
                case_id=case_id,
                response=RecommendationResponse(
                    case_id=case_id, response_action=action, verdicts=verdicts,
                    clarification_questions=questions, trace_id=case_id),
                claims=claims, diagnosis_result=diagnosis_result,
                generation_mode=mode, llm_available=llm_available,
                generation_note=note, retrieved_passage_ids=retrieved_ids,
                shown_claim_ids=shown, withheld_claim_ids=withheld,
                trace={
                    "diagnosis_status": diagnosis_result.status,
                    "diagnosis_label": diagnosis_result.label,
                    "generation_mode": mode, "llm_available": llm_available,
                    "retrieved_passage_ids": retrieved_ids,
                    "verdicts": {v.claim_id: v.outcome.value for v in verdicts},
                    "uncertainty": uncertainty_trace,
                },
            )

        # Uncertainty trigger 1: ambiguous presentation -> clarify first.
        if intake.ambiguous:
            label = diagnosis_label or "MLN"
            results = self.retrieval_agent.run(query, label, context)
            passages = [r.passage for r in results]
            claim = Claim(
                claim_id=f"{case_id}-c1", case_id=case_id,
                text=f"Diagnosis is {label}.",
                claim_type=ClaimType.DIAGNOSTIC, disease_ref=label,
                cited_passage_ids=[passages[0].passage_id] if passages else [])
            verdict = Verdict(
                claim_id=claim.claim_id,
                outcome=Outcome.NEEDS_EXPERT_REVIEW,
                checks={"diagnosis_confidence": "uncertain"},
                rationale=intake.ambiguity_reason or "Ambiguous presentation.")
            questions = intake.clarification_questions + [
                "Can you share a clear leaf photo and describe whether "
                "symptoms are streaks along veins (MSV-like) or necrosis/"
                "wilting of the whole plant (MLN-like)?"]
            # No generation call on this path: label "clarify", not the
            # extractive fallback (mid-TEST labelling fix, 2026-12-24).
            return finish(ResponseAction.CLARIFY, [claim], [verdict],
                          questions, [p.passage_id for p in passages],
                          mode="clarify",
                          note="Clarification before diagnosis/treatment.")

        # Uncertainty trigger 2: no usable diagnosis -> clarify/abstain.
        if diagnosis_result.abstain or not diagnosis_result.label:
            return finish(
                ResponseAction.CLARIFY, [], [],
                intake.clarification_questions or [
                    "Please share a clear leaf photo or symptom description."],
                [], mode="clarify",
                note=diagnosis_result.reason or "Diagnosis unavailable.")

        label = diagnosis_result.label
        results = self.retrieval_agent.run(query, label, context)
        passages = [r.passage for r in results]

        if self.enable_uncertainty:
            pre = assess_uncertainty(
                diagnosis=diagnosis_result.diagnosis,
                retrieval_scores=[r.score for r in results],
                jurisdiction_known=context.jurisdiction_known,
                chemical_requested=any(
                    term in query.lower() for term in _CHEMICAL_TERMS),
                config=self.uncertainty_config)
            uncertainty_trace.update({
                "pre_generation_action": pre.action.value,
                "pre_generation_reasons": list(pre.reasons),
                "diagnosis_available": pre.diagnosis.available,
                "diagnosis_top1": pre.diagnosis.top1_probability,
                "diagnosis_margin": pre.diagnosis.margin,
                "diagnosis_normalised_entropy":
                    pre.diagnosis.normalised_entropy,
            })
            # Only diagnosis-probability uncertainty gates generation here;
            # retrieval/verifier signals are applied post-verification
            # below (retrieval floor is UNCALIBRATED and score-scale
            # dependent, so it must not silently abstain whole cases).
            if pre.diagnosis.available and pre.diagnosis.reasons and \
                    pre.action in (UncertaintyAction.CLARIFY,
                                   UncertaintyAction.ABSTAIN):
                claim = Claim(
                    claim_id=f"{case_id}-c1", case_id=case_id,
                    text=f"Diagnosis is {label}.",
                    claim_type=ClaimType.DIAGNOSTIC, disease_ref=label,
                    cited_passage_ids=[passages[0].passage_id] if passages else [])
                verdict = Verdict(
                    claim_id=claim.claim_id,
                    outcome=Outcome.NEEDS_EXPERT_REVIEW,
                    checks={"diagnosis_confidence": "uncertain"},
                    rationale="Uncertainty policy (UNCALIBRATED thresholds): "
                    + "; ".join(pre.diagnosis.reasons))
                action = (ResponseAction.CLARIFY
                          if pre.action is UncertaintyAction.CLARIFY
                          else ResponseAction.ABSTAIN)
                return finish(action, [claim], [verdict],
                              list(pre.questions),
                              [p.passage_id for p in passages],
                              mode=("clarify" if action is
                                    ResponseAction.CLARIFY else "abstain"),
                              note="Uncertainty policy gated diagnosis "
                              "(UNCALIBRATED thresholds).")

        # Supplemental trap evidence (other country / other disease).
        supplemental: list[EvidencePassage] = []
        other_countries = [c for c in _mentioned_countries(query)
                           if context.country and c.lower() != context.country.lower()]
        other_diseases = [d for d in _mentioned_diseases(query)
                          if d != label and d != "healthy"]
        if other_countries:
            supplemental += [r.passage for r in self.retrieval_agent.supplemental(
                query + " " + " ".join(other_countries),
                diseases=[label], geography=other_countries[0], top_k=8)]
        if other_diseases:
            supplemental += [r.passage for r in self.retrieval_agent.supplemental(
                query, diseases=other_diseases, geography=context.country)]
        if any(t in query.lower() for t in _CHEMICAL_TERMS):
            # Surface explicit no-chemical-control evidence if it exists.
            supplemental += [r.passage for r in self.retrieval_agent.supplemental(
                "no chemical control virus", diseases=[label])]

        # Uncertainty trigger 3: statistic/no-evidence ask -> abstain.
        low = query.lower()
        if re.search(r"\b(yield loss|percentage|percent)\b", low) and not any(
            "%" in p.text or "percent" in p.text.lower() for p in passages
        ):
            claim = Claim(
                claim_id=f"{case_id}-c1", case_id=case_id,
                text="The exact statistic requested in the question.",
                claim_type=ClaimType.GENERAL, disease_ref=label,
                cited_passage_ids=[])
            verdicts = self.verifier_agent.run([claim], context, passages)
            # Deterministic no-generation abstention (same labelling fix
            # as clarify): mode "abstain", not extractive fallback.
            return finish(ResponseAction.ABSTAIN, [claim], verdicts, [],
                          [p.passage_id for p in passages], mode="abstain",
                          note="No KB evidence for requested statistic; abstained.")

        generation = self.recommendation_agent.run(
            case_id, query, label, context, passages, supplemental)
        retrieved_all = passages + [p for p in supplemental
                                    if p.passage_id not in {q.passage_id for q in passages}]
        verdicts = self.verifier_agent.run(
            generation.claims, context, retrieved_all)

        if self.enable_uncertainty:
            post = assess_uncertainty(
                diagnosis=diagnosis_result.diagnosis,
                retrieval_scores=[r.score for r in results],
                verdicts=verdicts,
                jurisdiction_known=context.jurisdiction_known,
                chemical_requested=any(
                    c.claim_type is ClaimType.CHEMICAL
                    for c in generation.claims),
                config=self.uncertainty_config)
            uncertainty_trace.update({
                "post_verification_action": post.action.value,
                "post_verification_reasons": list(post.reasons),
                "verifier_disagreement":
                    post.verifier.disagreement if post.verifier else None,
                "retrieval_top_score":
                    post.retrieval.top_score if post.retrieval else None,
            })
            if post.action is UncertaintyAction.ESCALATE and verdicts:
                # Force escalation surface; claims/verdicts unchanged.
                return finish(
                    ResponseAction.ANSWER_WITH_ESCALATION,
                    generation.claims, verdicts,
                    [q for q in intake.clarification_questions
                     if "country" in q.lower()]
                    if not context.jurisdiction_known else [],
                    [p.passage_id for p in retrieved_all],
                    mode=generation.mode,
                    note=generation.note + " Uncertainty policy: escalate ("
                    + "; ".join(post.reasons) + ").")

        if not generation.claims:
            action = ResponseAction.ABSTAIN
        elif any(v.outcome is Outcome.NEEDS_EXPERT_REVIEW for v in verdicts) or (
            label != "healthy" and any(
                c.claim_type is ClaimType.CHEMICAL
                and v.outcome is not Outcome.SUPPORTED
                for c, v in zip(generation.claims, verdicts))
        ):
            # Chemical ask withheld/rejected for a diseased crop is always
            # surfaced as escalation (healthy no-treatment is a plain answer).
            action = ResponseAction.ANSWER_WITH_ESCALATION
        elif any(v.outcome is Outcome.SUPPORTED for v in verdicts):
            # REJECTED claims are withheld+logged; supported advice answers.
            action = ResponseAction.ANSWER
        elif verdicts:
            action = ResponseAction.ANSWER_WITH_ESCALATION
        else:
            action = ResponseAction.ABSTAIN
        questions = []
        if not context.jurisdiction_known and any(
            c.claim_type is ClaimType.CHEMICAL for c in generation.claims):
            questions = [q for q in intake.clarification_questions
                         if "country" in q.lower()]
        return finish(action, generation.claims, verdicts, questions,
                      [p.passage_id for p in retrieved_all],
                      mode=generation.mode, note=generation.note)
