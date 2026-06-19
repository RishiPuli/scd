# app.py  — SCD Detection Web App (Flask backend)
# Run:  python app.py
# ─────────────────────────────────────────────────────────────

import os, sys, json, traceback
from pathlib import Path

from flask import Flask, request, jsonify, render_template, abort
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ── Tell Python where the model package lives ─────────────────
sys.path.insert(0, str(Path(__file__).parent))
from model.predictor import SCDPredictor

# ── Config ────────────────────────────────────────────────────
MODEL_PATH   = Path(__file__).parent.parent / "scd_best_model.keras"
MAX_BYTES    = 20 * 1024 * 1024                 # 20 MB upload limit
ALLOWED_EXT  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

# ── Load model ONCE at startup ────────────────────────────────
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at: {MODEL_PATH}\n"
        "Please place 'scd_best_model.keras' in the parent folder of app/."
    )

predictor = SCDPredictor(str(MODEL_PATH))
print(f"[app] Server ready — model loaded from {MODEL_PATH}")


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # ── Validate file presence ────────────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    ext = Path(secure_filename(file.filename)).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({
            "error": f"Unsupported file type '{ext}'. "
                     f"Allowed: {', '.join(sorted(ALLOWED_EXT))}"
        }), 415

    # ── Read bytes & run inference ────────────────────────────
    try:
        file_bytes = file.read()
        if len(file_bytes) == 0:
            return jsonify({"error": "Uploaded file is empty."}), 400

        result = predictor.predict(file_bytes)
        return jsonify(result), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 422
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Internal server error during inference."}), 500


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File too large. Maximum size is 20 MB."}), 413


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
