# SCD Detect — Sickle Cell Disease AI Web Application

## Quick Start

```bash
cd d:\Academics\minor\app
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:5000** in your browser.

---

## Project Structure

```
minor/
├── scd_best_model.keras          ← your trained model (required here)
└── app/
    ├── app.py                    ← Flask backend (run this)
    ├── requirements.txt
    ├── model/
    │   ├── __init__.py
    │   └── predictor.py          ← model loading & inference logic
    ├── static/
    │   ├── style.css             ← full design system
    │   └── script.js             ← frontend logic
    └── templates/
        └── index.html            ← main UI
```

## API

### POST /predict

**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "prediction": "Sickle" | "Normal",
  "confidence": 94.23,
  "probability": 0.942312,
  "explanation": "...",
  "metrics": {
    "accuracy": 0.9412,
    "auc": 0.9801,
    "precision": 0.9375,
    "recall": 0.9375,
    "f1_score": 0.9375
  }
}
```

## Notes
- Model is loaded **once** at startup — no per-request reload overhead.
- Preprocessing mirrors training: CLAHE → resize 260×260 → min-max normalise.
- Inference uses **8× Test-Time Augmentation** (4 rotations × 2 flips) for robustness.
- For research / screening purposes only. Not a substitute for clinical diagnosis.
