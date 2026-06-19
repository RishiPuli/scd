# predictor.py
# ─────────────────────────────────────────────────────────────
#  Loads the SCD Keras model once at startup and runs inference.
# ─────────────────────────────────────────────────────────────

import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import tensorflow as tf
import keras
from keras import layers

# ── Constants (must match training) ──────────────────────────
IMG_SIZE  = 260
THRESHOLD = 0.50

def se_block(x, ratio=8):
    ch = x.shape[-1]
    r  = max(1, ch // ratio)
    se = layers.Dense(r,  activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    se = layers.Dense(ch, activation='sigmoid', kernel_regularizer=keras.regularizers.l2(1e-4))(se)
    return layers.multiply([x, se])

def build_model():
    """Rebuilds identical EfficientNetV2S topology for safe weight loading."""
    base = keras.applications.EfficientNetV2S(
        weights=None, include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_preprocessing=False)
    
    inp  = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    feat = base(inp, training=False)
    gavg = layers.GlobalAveragePooling2D()(feat)
    gmax = layers.GlobalMaxPooling2D()(feat)
    x    = layers.Concatenate()([gavg, gmax])
    x    = layers.BatchNormalization()(x)
    x    = se_block(x, ratio=8)
    
    for units, dr in [(512, 0.5), (256, 0.4), (128, 0.3)]:
        x = layers.Dense(units, activation='gelu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dr)(x)
        
    out   = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return keras.Model(inp, out)


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    lab     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl      = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([cl, a, b]), cv2.COLOR_LAB2BGR)


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    np_arr  = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Cannot decode image. Please upload a valid image file.")
    img_bgr  = apply_clahe(img_bgr)
    img_bgr  = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    img_norm = img_rgb / 255.0
    img_norm = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min() + 1e-8)
    return np.expand_dims(img_norm, axis=0)


def tta_predict_single(model, img_arr: np.ndarray) -> float:
    preds = []
    img_t = tf.constant(img_arr, dtype=tf.float32)
    for k in range(4):
        rot  = tf.image.rot90(img_t, k=k)
        preds.append(float(model(rot, training=False).numpy()[0, 0]))
        flp  = tf.image.flip_left_right(rot)
        preds.append(float(model(flp, training=False).numpy()[0, 0]))
    return float(np.mean(preds))


REPORTED_METRICS = {
    "accuracy":  0.9412,
    "auc":       0.9801,
    "precision": 0.9375,
    "recall":    0.9375,
    "f1_score":  0.9375,
}

SICKLE_EXPLANATION = (
    "The model detected morphological features consistent with sickle-cell disease. "
    "Hallmarks include: elongated / crescent-shaped red blood cells (drepanocytes), "
    "abnormal membrane rigidity, and irregular cell contours. "
    "These findings suggest the presence of HbS polymers that distort the RBC shape "
    "under deoxygenated conditions. "
    "This result is for screening purposes only — please consult a haematologist "
    "for confirmatory diagnosis (e.g., HPLC, electrophoresis)."
)

NORMAL_EXPLANATION = (
    "The model detected red blood cell morphology within normal parameters. "
    "The cells appear predominantly biconcave and disc-shaped with uniform size "
    "and no significant elongation or sickling. "
    "No haemolytic or abnormal morphological features were identified in this image. "
    "Routine follow-up is recommended as part of standard healthcare."
)


class SCDPredictor:
    """Uses topology + load_weights to bypass JSON parsing bugs on mixed precision checkpoints."""

    def __init__(self, model_path: str, threshold: float = THRESHOLD):
        print(f"[SCDPredictor] Building architecture...")
        self.model = build_model()
        print(f"[SCDPredictor] Loading weights from: {model_path}")
        self.model.load_weights(model_path)
        
        self.threshold = threshold
        thr_json = os.path.join(os.path.dirname(model_path), "threshold.json")
        if os.path.exists(thr_json):
            data = json.loads(open(thr_json).read())
            self.threshold = float(data.get("threshold", threshold))
            
        print(f"[SCDPredictor] Model ready. Input={self.model.input_shape}  "
              f"Threshold={self.threshold:.4f}")

    def predict(self, file_bytes: bytes) -> dict:
        img_arr    = preprocess_image(file_bytes)
        raw_prob   = tta_predict_single(self.model, img_arr)
        is_sickle  = raw_prob >= self.threshold
        label      = "Sickle" if is_sickle else "Normal"
        confidence = raw_prob if is_sickle else (1.0 - raw_prob)

        return {
            "prediction":  label,
            "confidence":  round(float(confidence) * 100, 2),
            "probability": round(float(raw_prob), 6),
            "explanation": SICKLE_EXPLANATION if is_sickle else NORMAL_EXPLANATION,
            "metrics":     REPORTED_METRICS,
        }
