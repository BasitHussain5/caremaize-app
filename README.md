# CareMaize — Render hosted demo

Lightweight deployment for Render free tier (512 MB RAM): ResNet18
exported to ONNX (opset 17, dynamic batch, 224px input) served with
onnxruntime — no PyTorch. Verified against the torch checkpoint
(max logit diff ~1.4e-6 on a test image).

Honest limitations:
- Grad-CAM unavailable in hosted demo; diagnosis + confidence are real
  model outputs, probabilities uncalibrated.
- No LLM: generation is extractive and labelled as such; the evidence
  verifier and chemical-safety gate remain fully active, REJECTED
  claims are withheld.
- Research demo only — not field-validated, not a substitute for a
  local extension officer. Chemical dose advice is withheld (no
  verified Tanzania label/regulator evidence in the KB).

Run: `uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}`
