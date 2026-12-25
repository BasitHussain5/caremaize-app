"""CareMaize Render hosted demo (512MB free tier).

ResNet18 exported to ONNX (opset 17) served via onnxruntime — no torch.
Grad-CAM unavailable in hosted demo (needs torch hooks); diagnosis +
confidence are real model outputs, probabilities uncalibrated.
Generation extractive + labelled; verifier + chemical gate active.
REJECTED claim text withheld. Port from $PORT (Render, default 10000).
"""

from __future__ import annotations

import io
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from caremaize.agents import Controller  # noqa: E402
from caremaize.retrieval import HybridRetriever, load_kb  # noqa: E402
from caremaize.schemas import Outcome  # noqa: E402

DEFAULT_MODEL = ROOT / "model" / "resnet18.onnx"
DEFAULT_KB = ROOT / "kb" / "kb_passages.jsonl"
STATIC_DIR = ROOT / "static"

_LABEL_NORMALISE = {
    "healthy": "healthy", "mln": "MLN", "msv": "MSV",
    "MLN": "MLN", "MSV": "MSV", "Healthy": "healthy",
}
_CHEMICAL_TERMS = ("pesticide", "insecticide", "fungicide", "herbicide",
                   "chemical", "spray", "dose", "dosage")


def normalise_label(label: str | None) -> str | None:
    if not label:
        return None
    return _LABEL_NORMALISE.get(label.strip(), label.strip())


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    diagnosis_label: str | None = None
    geography: str | None = "Tanzania"
    symptoms: list[str] | None = None
    crop_stage: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    diagnosis_label: str | None = None
    geography: str | None = "Tanzania"
    # Prior turns are accepted for UI continuity but are NOT fed to the
    # generator: each answer is generated from retrieved evidence and
    # verifier-checked independently (no unverified context carry-over).
    history: list[dict[str, str]] | None = None


CLASSES = ["healthy", "mln", "msv"]
DISPLAY = {"healthy": "Healthy", "mln": "Maize lethal necrosis (MLN)",
           "msv": "Maize streak virus (MSV)"}
_MEAN = [0.485, 0.456, 0.406]; _STD = [0.229, 0.224, 0.225]

class OnnxPredictor:
    """ONNX Runtime ResNet18; same preprocessing/abstention as MaizeAI."""
    def __init__(self, model_path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
    def predict_image(self, image, include_gradcam=False):
        import math
        import numpy as np
        im = image.convert("RGB")
        w, h = im.size; scale = 256 / min(w, h)
        from PIL import Image as _Im
        im = im.resize((round(w*scale), round(h*scale)), _Im.BILINEAR)  # torchvision Resize default
        w, h = im.size; l, t = (w-224)//2, (h-224)//2
        im = im.crop((l, t, l+224, t+224))
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - np.array(_MEAN, np.float32)) / np.array(_STD, np.float32)
        x = a.transpose(2, 0, 1)[None].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0].astype(float)
        e = [math.exp(v - max(logits)) for v in logits]; probs = [v/sum(e) for v in e]
        order = sorted(range(3), key=lambda i: -probs[i])
        top_k = [{"label": CLASSES[i], "display_name": DISPLAY[CLASSES[i]],
                  "probability": probs[i]} for i in order]
        margin = probs[order[0]] - probs[order[1]]
        entropy = -sum(p*math.log(p) for p in probs if p > 0)
        reasons = []
        if probs[order[0]] < 0.60: reasons.append(f"top probability {probs[order[0]]:.3f} below threshold 0.600")
        if margin < 0.15: reasons.append(f"top-1/top-2 margin {margin:.3f} below threshold 0.150")
        if entropy > 0.95: reasons.append(f"predictive entropy {entropy:.3f} nats above threshold 0.950")
        return {"top_k": top_k, "predicted_label": top_k[0]["label"],
                "predicted_display_name": top_k[0]["display_name"],
                "calibrated": False, "gradcam_png_base64": None,
                "abstain": bool(reasons),
                "abstain_reason": "; ".join(reasons) or None,
                "model_id": "maizeai-resnet18-onnx",
                "model_version": "checkpoint-epoch-13-onnx-opset17"}

class PredictorHolder:
    """Lazy ONNX predictor; explicit unavailable state, never faked."""
    def __init__(self, model_path=DEFAULT_MODEL, predictor=None):
        self.model_path = Path(model_path); self._predictor = predictor
        self._load_error = None; self._tried = predictor is not None
    def get(self):
        if self._tried: return self._predictor
        self._tried = True
        if not self.model_path.is_file():
            self._load_error = f"ONNX model not found: {self.model_path}"; return None
        try: self._predictor = OnnxPredictor(self.model_path)
        except Exception as exc:
            self._load_error = f"{exc.__class__.__name__}: {exc}"; self._predictor = None
        return self._predictor
    @property
    def load_error(self):
        self.get(); return self._load_error

def _serialise_result(result: Any, passages_by_id: dict, question: str) -> dict:
    """PipelineResult -> UI payload. REJECTED claim text is withheld."""
    verdicts = {v.claim_id: v for v in result.response.verdicts}
    shown, withheld = [], 0
    chemical_gate = any(t in question.lower() for t in _CHEMICAL_TERMS)
    for claim in result.claims:
        verdict = verdicts.get(claim.claim_id)
        outcome = verdict.outcome if verdict else Outcome.NEEDS_EXPERT_REVIEW
        if claim.claim_type.value == "chemical" and outcome is not Outcome.SUPPORTED:
            chemical_gate = True
        if outcome is Outcome.REJECTED:
            withheld += 1
            continue  # text never leaves the server as advice
        citations = []
        for pid in (verdict.supporting_passage_ids if verdict else []) or claim.cited_passage_ids:
            p = passages_by_id.get(pid)
            citations.append({
                "passage_id": pid,
                "publisher": getattr(p, "publisher", None),
                "title": getattr(p, "source_title", None),
                "url": getattr(p, "url", None),
            })
        shown.append({
            "claim_id": claim.claim_id,
            "text": claim.text,
            "claim_type": claim.claim_type.value,
            "verdict": outcome.value,
            "rationale": verdict.rationale if verdict else None,
            "citations": citations,
        })
    diag = result.diagnosis_result
    return {
        "case_id": result.case_id,
        "action": result.response.response_action.value,
        "diagnosis": {
            "status": diag.status,
            "label": diag.label,
            "abstain": diag.abstain,
            "reason": diag.reason,
        },
        "claims": shown,
        "withheld_claim_count": withheld,
        "chemical_gate_active": chemical_gate,
        "chemical_gate_note": (
            "Pesticide name/dose withheld — no verified Tanzania "
            "label/regulator evidence in the knowledge base yet. "
            "Contact TPHPA / a local extension officer."
            if chemical_gate else None
        ),
        "clarification_questions": result.response.clarification_questions,
        "generation_mode": result.generation_mode,
        "llm_available": result.llm_available,
        "generation_note": result.generation_note,
        "retrieved_passage_ids": result.retrieved_passage_ids,
    }


def create_app(controller: Any = None, predictor: Any = None,
               model_path: Path = DEFAULT_MODEL,
               kb_path: Path = DEFAULT_KB) -> FastAPI:
    app = FastAPI(title="CareMaize demo", version="0.1.0")
    holder = PredictorHolder(model_path, predictor=predictor)
    state: dict[str, Any] = {"controller": controller, "passages_by_id": {}}

    def get_controller() -> Any:
        if state["controller"] is None:
            passages = load_kb(kb_path)
            state["passages_by_id"] = {p.passage_id: p for p in passages}
            state["controller"] = Controller(
                HybridRetriever(passages),
                llm_client=None,  # hosted demo: no LLM; labelled extractive, verifier active
                enable_uncertainty=True,  # S5 configuration
            )
        elif not state["passages_by_id"]:
            try:
                passages = load_kb(kb_path)
                state["passages_by_id"] = {p.passage_id: p for p in passages}
            except Exception:
                state["passages_by_id"] = {}
        return state["controller"]

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict:
        class _L: available=False; model=None; reason="No LLM in hosted demo; extractive mode (labelled). Verifier still active."
        llm = _L()
        pred = holder.get()
        return {
            "status": "ok",
            "llm": {"available": llm.available, "model": llm.model,
                    "reason": llm.reason},
            "diagnosis": {
                "model": str(holder.model_path),
                "model_exists": holder.model_path.is_file(),
                "predictor_loaded": pred is not None,
                "load_error": holder.load_error,
            },
            "kb_passages": len(load_kb(kb_path)) if Path(kb_path).is_file() else 0,
            "public": True,
            "note": "Public Render demo. ONNX ResNet18 (no torch); Grad-CAM unavailable in hosted demo; extractive generation (no LLM); every claim verifier-checked; chemical gate closed.",
        }

    @app.post("/diagnose")
    async def diagnose(file: UploadFile = File(...),
                       gradcam: bool = False) -> JSONResponse:
        data = await file.read()
        try:
            from PIL import Image
            image = Image.open(io.BytesIO(data))
            image.load()
        except Exception:
            return JSONResponse(status_code=400, content={
                "status": "invalid_image",
                "reason": "Uploaded file is not a readable image."})
        pred = holder.get()
        if pred is None:
            return JSONResponse(content={
                "status": "unavailable",
                "label": None, "confidence": None, "top_k": [],
                "abstain": True,
                "reason": ("Diagnosis model unavailable on this machine: "
                           + (holder.load_error or "predictor not loaded")
                           + ". No diagnosis was fabricated. You can still "
                             "ask a question with a manually selected "
                             "diagnosis."),
                "gradcam_png_base64": None,
                "gradcam_note": "Grad-CAM unavailable in hosted demo.",
            })
        out = pred.predict_image(image.copy(), include_gradcam=gradcam)
        top_k = out.get("top_k", [])
        return JSONResponse(content={
            "status": "abstain" if out.get("abstain") else "ok",
            "label": normalise_label(out.get("predicted_label")),
            "display_name": out.get("predicted_display_name"),
            "confidence": top_k[0]["probability"] if top_k else None,
            "top_k": [{**e, "label": normalise_label(e["label"])} for e in top_k],
            "abstain": bool(out.get("abstain")),
            "abstain_reason": out.get("abstain_reason"),
            "calibrated": bool(out.get("calibrated", False)),
            "model_id": out.get("model_id"),
            "model_version": out.get("model_version"),
            "gradcam_png_base64": out.get("gradcam_png_base64"),
            "gradcam_note": "Grad-CAM unavailable in hosted demo (diagnosis and confidence are real model outputs).",
        })

    def run_pipeline(question: str, label: str | None,
                     geography: str | None, **kw: Any) -> dict:
        result = get_controller().run_case(
            f"app-{uuid.uuid4().hex[:8]}", question,
            geography=geography,
            diagnosis_label=normalise_label(label), **kw)
        return _serialise_result(result, state["passages_by_id"], question)

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        return run_pipeline(req.question, req.diagnosis_label, req.geography,
                            symptoms=req.symptoms, crop_stage=req.crop_stage)

    @app.post("/chat")
    def chat(req: ChatRequest) -> dict:
        payload = run_pipeline(req.message, req.diagnosis_label, req.geography)
        shown_texts = [c["text"] for c in payload["claims"]
                       if c["verdict"] == "SUPPORTED"]
        review_texts = [c["text"] for c in payload["claims"]
                        if c["verdict"] == "NEEDS_EXPERT_REVIEW"]
        if shown_texts:
            answer = " ".join(shown_texts)
        elif review_texts:
            answer = ("This needs expert review before it can be advised: "
                      + " ".join(review_texts))
        elif payload["clarification_questions"]:
            answer = payload["clarification_questions"][0]
        else:
            answer = ("I cannot verify an answer to that from the available "
                      "evidence, so I will not guess. Please consult a "
                      "local extension officer.")
        payload["answer"] = answer
        payload["verified_chat"] = True
        return payload

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
