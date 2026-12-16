"""
CropCare AI — Flask Backend Server
Inference API for MobileNetV2 Crop Disease Diagnosis and Severity Assessment.

Endpoints:
  GET  /api/health   - Server health and model status
  POST /api/predict  - Evaluates leaf image, returns top predictions and severity metrics
  GET  /             - Serves frontend static application
"""

import os
import sys
import io
import json
import threading
from flask import Flask, request, jsonify, send_from_directory

# Protect standard streams against invalid console handles on Windows.
# In Windows terminals, WriteConsoleW can raise OSError [Errno 22] Invalid argument
# when stdout is redirected, closed, or detached in background/reloader processes.
class SafeStreamWrapper:
    """Wraps stream to safely handle Windows console EINVAL ([Errno 22]) errors."""
    def __init__(self, stream):
        self._stream = stream

    def write(self, data):
        try:
            if self._stream and not getattr(self._stream, "closed", False):
                return self._stream.write(data)
        except OSError as e:
            if getattr(e, "errno", None) == 22:
                return len(data)
            raise
        return len(data)

    def flush(self):
        try:
            if self._stream and not getattr(self._stream, "closed", False):
                self._stream.flush()
        except OSError as e:
            if getattr(e, "errno", None) == 22:
                return
            raise

    def __getattr__(self, attr):
        return getattr(self._stream, attr)

if sys.platform.startswith("win"):
    if sys.stdout and not isinstance(sys.stdout, SafeStreamWrapper):
        sys.stdout = SafeStreamWrapper(sys.stdout)
    if sys.stderr and not isinstance(sys.stderr, SafeStreamWrapper):
        sys.stderr = SafeStreamWrapper(sys.stderr)

def safe_print(*args, **kwargs):
    """
    Safely prints diagnostic text to stdout without letting Windows console
    OSError [Errno 22] Invalid argument crash the inference pipeline.
    """
    try:
        print(*args, **kwargs)
    except OSError as e:
        if getattr(e, "errno", None) == 22:
            pass
        else:
            raise
    except Exception:
        pass

# Optional CORS support
try:
    from flask_cors import CORS
    HAS_CORS = True
except ImportError:
    HAS_CORS = False

from heuristics import (
    segment_and_extract_features,
    compute_crop_heuristic_scores,
    evaluate_hybrid_consensus
)

app = Flask(__name__, static_folder=".")
if HAS_CORS:
    CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)

@app.after_request
def add_cors_and_pna_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, PUT, DELETE"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFLITE_MODEL_PATH = os.path.join(BASE_DIR, "crop_disease_model.tflite")
MODEL_PATH = os.path.join(BASE_DIR, "crop_disease_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
DISEASE_GUIDANCE_PATH = os.path.join(BASE_DIR, "disease_guidance.json")

# Global model and class names holders
model = None
tflite_interpreter = None
tflite_input_index = None
tflite_output_index = None
model_backend = None
tflite_lock = threading.Lock()
class_names = []
crop_to_indices = {}
disease_guidance = {}

# --------------------------------------------------------------------------
# Configurable Uncertainty & Operational Decision Settings
# --------------------------------------------------------------------------
# Provisional confidence threshold (default 0.50 / 50%).
# Note: This is a provisional operational setting and has NOT been validated
# as a universal clinical or agricultural cutoff. It must be calibrated using
# domain-specific validation datasets for each target crop.
def parse_env_float(var_name, default_value, min_val=0.0, max_val=1.0):
    raw = os.environ.get(var_name)
    if raw is None or str(raw).strip() == "":
        return default_value
    try:
        val = float(str(raw).strip())
        if min_val <= val <= max_val:
            return val
        return default_value
    except (ValueError, TypeError):
        return default_value

DEFAULT_CONFIDENCE_THRESHOLD = 0.50
CONFIDENCE_THRESHOLD = parse_env_float("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)

# Ambiguity margin threshold (default 0.10 / 10%).
# Flags predictions where the probability gap between the #1 and #2 candidate
# within the crop is less than 10%, indicating high foliar symptom ambiguity.
DEFAULT_AMBIGUITY_MARGIN = 0.10
AMBIGUITY_MARGIN = parse_env_float("AMBIGUITY_MARGIN", DEFAULT_AMBIGUITY_MARGIN)

# Canonical aliases mapping user-facing and formatted crop names to model prefixes in class_names.json
CROP_ALIASES = {
    "apple": "Apple",
    "blueberry": "Blueberry",
    "cherry": "Cherry_(including_sour)",
    "cherry (including sour)": "Cherry_(including_sour)",
    "cherry_(including_sour)": "Cherry_(including_sour)",
    "corn": "Corn_(maize)",
    "corn (maize)": "Corn_(maize)",
    "corn_(maize)": "Corn_(maize)",
    "maize": "Corn_(maize)",
    "grape": "Grape",
    "orange": "Orange",
    "peach": "Peach",
    "bell pepper": "Pepper,_bell",
    "pepper, bell": "Pepper,_bell",
    "pepper,_bell": "Pepper,_bell",
    "pepper": "Pepper,_bell",
    "potato": "Potato",
    "raspberry": "Raspberry",
    "soybean": "Soybean",
    "squash": "Squash",
    "strawberry": "Strawberry",
    "tomato": "Tomato",
}

def resolve_crop(crop_input):
    """
    Dynamically resolves a crop name to the exact prefix in class_names.json
    and returns its corresponding model output indices.
    """
    if not crop_input or not isinstance(crop_input, str):
        return None, None

    cleaned = crop_input.strip()
    key = cleaned.lower()

    # 1. Alias lookup
    target_prefix = CROP_ALIASES.get(key)

    # 2. Case-insensitive direct prefix lookup
    if not target_prefix:
        for prefix in crop_to_indices:
            if prefix.lower() == key:
                target_prefix = prefix
                break

    # 3. Alphanumeric canonical fallback (e.g. 'cornmaize')
    if not target_prefix:
        import re
        norm_key = re.sub(r'[^a-z0-9]', '', key)
        for prefix in crop_to_indices:
            if re.sub(r'[^a-z0-9]', '', prefix.lower()) == norm_key:
                target_prefix = prefix
                break

    if target_prefix and target_prefix in crop_to_indices:
        return target_prefix, crop_to_indices[target_prefix]

    return None, None

def load_resources():
    global model, tflite_interpreter, tflite_input_index, tflite_output_index, model_backend
    global class_names, crop_to_indices, disease_guidance
    
    # 1. Load class names and dynamically index by crop prefix
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        
        crop_to_indices = {}
        for idx, name in enumerate(class_names):
            prefix = name.split("___")[0] if "___" in name else name
            crop_to_indices.setdefault(prefix, []).append(idx)

        print(f"[CropCare AI] Loaded {len(class_names)} class names across {len(crop_to_indices)} crop categories.")
    else:
        print(f"[CropCare AI] Warning: {CLASS_NAMES_PATH} not found.")

    # 2. Load disease prevention and management guidance knowledge base
    if os.path.exists(DISEASE_GUIDANCE_PATH):
        with open(DISEASE_GUIDANCE_PATH, "r", encoding="utf-8") as f:
            disease_guidance = json.load(f)
        print(f"[CropCare AI] Loaded verified guidance for {len(disease_guidance)} classes.")
    else:
        print(f"[CropCare AI] Warning: {DISEASE_GUIDANCE_PATH} not found.")

    # 3. Prefer lightweight TFLite/LiteRT model when available (low memory for cloud free tiers)
    if os.path.exists(TFLITE_MODEL_PATH):
        interpreter_cls = None
        backend_name = None
        for mod_name, attr_name, label in [
            ("ai_edge_litert.interpreter", "Interpreter", "litert"),
            ("tflite_runtime.interpreter", "Interpreter", "tflite_runtime"),
        ]:
            try:
                mod = __import__(mod_name, fromlist=[attr_name])
                interpreter_cls = getattr(mod, attr_name)
                backend_name = label
                break
            except ImportError:
                continue

        if interpreter_cls is None:
            try:
                import tensorflow as tf
                interpreter_cls = tf.lite.Interpreter
                backend_name = "tf_lite"
            except ImportError:
                pass

        if interpreter_cls is not None:
            try:
                print(f"[CropCare AI] Loading TFLite model from {TFLITE_MODEL_PATH} ({backend_name})...")
                tflite_interpreter = interpreter_cls(model_path=TFLITE_MODEL_PATH)
                tflite_interpreter.allocate_tensors()
                tflite_input_index = tflite_interpreter.get_input_details()[0]["index"]
                tflite_output_index = tflite_interpreter.get_output_details()[0]["index"]
                model_backend = backend_name
                print(f"[CropCare AI] MobileNetV2 TFLite model loaded via {backend_name}.")
                return
            except Exception as e:
                print(f"[CropCare AI] Error loading TFLite model: {e}")
                tflite_interpreter = None

    # 4. Fallback: Load full Keras model if TensorFlow is installed
    try:
        import tensorflow as tf
        if os.path.exists(MODEL_PATH):
            print(f"[CropCare AI] Loading Keras model from {MODEL_PATH}...")
            model = tf.keras.models.load_model(MODEL_PATH)
            model_backend = "keras"
            print("[CropCare AI] MobileNetV2 Keras model successfully loaded into memory.")
        else:
            print(f"[CropCare AI] Warning: {MODEL_PATH} not found.")
    except ImportError:
        print("[CropCare AI] Note: Neither ai-edge-litert nor TensorFlow is installed in the current environment.")
        print("To enable model inference, run: pip install -r requirements.txt")
    except Exception as e:
        print(f"[CropCare AI] Error loading model: {e}")

# Preload on launch
load_resources()

@app.route("/")
def index():
    """Serves the main landing page"""
    return send_from_directory(".", "index.html")

@app.route("/<path:path>")
def static_files(path):
    """Serves static files (detection.html, about.html, css, js, assets)"""
    return send_from_directory(".", path)

@app.route("/api/health", methods=["GET", "OPTIONS"])
def health():
    """Health check endpoint for frontend status indicator"""
    if request.method == "OPTIONS":
        return "", 204
    return jsonify({
        "status": "online",
        "service": "CropCare AI Inference API",
        "model_loaded": (tflite_interpreter is not None) or (model is not None),
        "model_backend": model_backend,
        "classes_count": len(class_names),
        "crops_count": len(crop_to_indices),
        "supported_crops": sorted(list(crop_to_indices.keys())),
        "guidance_loaded": len(disease_guidance) > 0,
        "guidance_count": len(disease_guidance),
        "target_size": [224, 224],
        "uncertainty_config": {
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "ambiguity_margin": AMBIGUITY_MARGIN,
            "calibration_notice": "Provisional operational threshold for research diagnostics; requires formal validation calibration."
        }
    })

@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    """
    Dual-Branch Diagnostic Engine:
    Branch 1: MobileNetV2 Deep Learning with Test-Time Augmentation (TTA) and Temperature Calibration
    Branch 2: Agronomic Computer Vision Heuristic Feature Extraction (Colorimetry, Lesion Morphology, Concentric Rings)
    Consensus: Dynamic Hybrid Arbiter to resolve overfitting and produce authentic diagnosis.
    """
    if request.method == "OPTIONS":
        return "", 204

    # 1. Validate file upload
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Expected form field 'file'."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename provided."}), 400

    # 2. Validate crop selection
    crop_input = request.form.get("crop", "").strip()
    if not crop_input:
        return jsonify({
            "error": "No crop specified. The 'crop' form field is required.",
            "supported_crops": sorted(list(crop_to_indices.keys()))
        }), 400

    resolved_prefix, matching_indices = resolve_crop(crop_input)
    if not resolved_prefix or not matching_indices:
        return jsonify({
            "error": f"Invalid crop '{crop_input}'. The selected crop is not supported or has no matching classes.",
            "supported_crops": sorted(list(crop_to_indices.keys()))
        }), 400

    if tflite_interpreter is None and model is None:
        return jsonify({
            "error": "The MobileNetV2 model is not currently loaded on the server.",
            "suggestion": "Ensure ai-edge-litert or tensorflow is installed and the model file exists."
        }), 503

    try:
        from PIL import Image
        import numpy as np

        # Read and prepare image
        file.seek(0)
        image_bytes = file.read()
        if not image_bytes:
            return jsonify({"error": "The uploaded file is empty."}), 400

        raw_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # ------------------------------------------------------------------
        # BRANCH 1: MACHINE LEARNING WITH TEST-TIME AUGMENTATION (TTA)
        # Smooths out orientation and zoom sensitivity to mitigate model overfitting
        # ------------------------------------------------------------------
        w, h = raw_image.size
        tta_views = [
            raw_image,
            raw_image.transpose(Image.FLIP_LEFT_RIGHT),
            raw_image.transpose(Image.FLIP_TOP_BOTTOM),
            raw_image.crop((w * 0.05, h * 0.05, w * 0.95, h * 0.95)),
            raw_image.rotate(180)
        ]

        batch = np.array([
            np.array(v.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
            for v in tta_views
        ])
        # Exact MobileNetV2 [-1, 1] scaling without requiring full TensorFlow import
        batch_preprocessed = (batch / 127.5) - 1.0

        if tflite_interpreter is not None:
            view_outputs = []
            with tflite_lock:
                for i in range(batch_preprocessed.shape[0]):
                    sample = np.ascontiguousarray(batch_preprocessed[i:i + 1], dtype=np.float32)
                    tflite_interpreter.set_tensor(tflite_input_index, sample)
                    tflite_interpreter.invoke()
                    view_outputs.append(tflite_interpreter.get_tensor(tflite_output_index)[0].copy())
            tta_predictions = np.array(view_outputs, dtype=np.float32) # shape: (5, 38)
        else:
            tta_predictions = model.predict(batch_preprocessed, verbose=0) # shape: (5, 38)

        # Average prediction across augmented spatial perspectives
        predictions = np.mean(tta_predictions, axis=0) # shape: (38,)
        tta_stds = np.std(tta_predictions, axis=0)
        tta_mean_variance = round(float(np.mean(tta_stds)), 4)

        # Full 38-class diagnostic readout (Audit Trail)
        ranked_all_38 = sorted(
            [
                {
                    "index": i,
                    "class_name": class_names[i] if i < len(class_names) else f"Class_{i}",
                    "crop": class_names[i].split("___")[0] if "___" in class_names[i] else class_names[i],
                    "confidence": float(predictions[i]),
                    "confidence_percentage": round(float(predictions[i]) * 100, 4)
                }
                for i in range(len(predictions))
            ],
            key=lambda item: item["confidence"],
            reverse=True
        )
        global_top = ranked_all_38[0] if ranked_all_38 else {"class_name": "None", "confidence_percentage": 0.0}

        # Crop-specific candidate extraction
        raw_crop_probs = [float(predictions[idx]) for idx in matching_indices]
        crop_classes = [class_names[idx] if idx < len(class_names) else f"Class_{idx}" for idx in matching_indices]

        # Softmax Temperature Scaling (T = 1.40) to soften overconfident, peaked model predictions
        temp = 1.40
        eps = 1e-7
        logits = np.log(np.maximum(raw_crop_probs, eps)) / temp
        exp_logits = np.exp(logits - np.max(logits))
        calibrated_crop_probs = exp_logits / np.sum(exp_logits)

        crop_candidates = []
        for i, class_name in enumerate(crop_classes):
            disease = class_name.split("___", 1)[1].replace("_", " ").strip() if "___" in class_name else class_name
            crop_candidates.append({
                "class_name": class_name,
                "disease": disease,
                "confidence": float(calibrated_crop_probs[i]),
                "confidence_percentage": round(float(calibrated_crop_probs[i]) * 100, 2),
                "raw_confidence": float(raw_crop_probs[i]),
                "raw_confidence_percentage": round(float(raw_crop_probs[i]) * 100, 2)
            })

        crop_candidates.sort(key=lambda item: item["confidence"], reverse=True)
        ml_best = crop_candidates[0]

        # ------------------------------------------------------------------
        # BRANCH 2: AGRONOMIC HEURISTIC FEATURE ANALYSIS
        # Extracts physical foliar biomarkers (colorimetry, concentric rings, lesion scale)
        # ------------------------------------------------------------------
        foliar_features = segment_and_extract_features(raw_image)
        heur_scores = compute_crop_heuristic_scores(foliar_features, resolved_prefix, crop_classes)

        heur_candidates = [
            {
                "class_name": c,
                "disease": c.split("___", 1)[1].replace("_", " ").strip() if "___" in c else c,
                "score": heur_scores.get(c, 0.0),
                "score_percentage": round(heur_scores.get(c, 0.0) * 100, 2)
            }
            for c in crop_classes
        ]
        heur_candidates.sort(key=lambda item: item["score"], reverse=True)
        heur_best = heur_candidates[0]

        # ------------------------------------------------------------------
        # BRANCH 3: HYBRID CONSENSUS ARBITER
        # Synthesizes deep learning features with phenotypic botanical evidence
        # ------------------------------------------------------------------
        primary_diagnosis, ranked_hybrid = evaluate_hybrid_consensus(
            crop_candidates, heur_scores, foliar_features, resolved_prefix
        )

        best_class = primary_diagnosis["predicted_class"]
        best_disease = primary_diagnosis["predicted_disease"]
        best_conf = primary_diagnosis["confidence"]
        best_conf_pct = primary_diagnosis["confidence_percentage"]

        # Terminal Audit Logging
        safe_print("\n" + "=" * 86)
        safe_print(f" [CropCare AI Dual-Branch Diagnosis] Specimen: '{file.filename}' | Crop: '{resolved_prefix}'")
        safe_print("-" * 86)
        safe_print(f"  🧠 ML Branch (MobileNetV2 + TTA):   {ml_best['class_name']} ({ml_best['confidence_percentage']}%) [TTA var: {tta_mean_variance}]")
        safe_print(f"  🔬 Heuristic Vision Branch:         {heur_best['class_name']} ({heur_best['score_percentage']}%) [Target Ring: {foliar_features['target_ring_index']}]")
        safe_print(f"  ⚖️  Consensus Arbiter Decision:      {best_class} ({best_conf_pct}%) [{primary_diagnosis['consensus_badge']}]")
        safe_print("-" * 86)
        safe_print(f"  Foliar Phenotyping: Healthy: {foliar_features['healthy_percentage']}% | Chlorosis: {foliar_features['chlorosis_percentage']}% | Necrosis: {foliar_features['necrosis_percentage']}% | Stage: {foliar_features['severity_level']}")
        safe_print("=" * 86 + "\n")

        # Top 5 ranked hybrid predictions
        top_predictions = [
            {
                "class_name": item["class_name"],
                "disease": item["disease"],
                "confidence": item["confidence"],
                "confidence_percentage": item["confidence_percentage"],
                "ml_confidence_percentage": item.get("ml_confidence_percentage", 0.0),
                "heuristic_confidence_percentage": item.get("heuristic_confidence_percentage", 0.0)
            }
            for item in ranked_hybrid[:5]
        ]

        # Uncertainty Evaluation on Fused Scores
        runner_up = ranked_hybrid[1] if len(ranked_hybrid) > 1 else None
        confidence_gap = (best_conf - runner_up["confidence"]) if runner_up else 1.0
        confidence_gap_pct = round(confidence_gap * 100, 2) if runner_up else 100.0

        is_low_confidence = best_conf < CONFIDENCE_THRESHOLD
        is_ambiguous = (confidence_gap < AMBIGUITY_MARGIN) and (len(ranked_hybrid) > 1)
        is_uncertain = is_low_confidence or is_ambiguous

        if is_low_confidence and is_ambiguous:
            uncertainty_reason = (
                f"We are only {best_conf_pct}% sure about this photo, and '{runner_up['disease']}' "
                f"({runner_up['confidence_percentage']}%) also looks very similar."
            )
        elif is_low_confidence:
            uncertainty_reason = f"We are only {best_conf_pct}% sure about this photo."
        elif is_ambiguous:
            uncertainty_reason = (
                f"The leaf markings look similar to both '{best_disease}' ({best_conf_pct}%) "
                f"and '{runner_up['disease']}' ({runner_up['confidence_percentage']}%)."
            )
        else:
            uncertainty_reason = None

        uncertainty_data = {
            "is_uncertain": is_uncertain,
            "is_low_confidence": is_low_confidence,
            "is_ambiguous": is_ambiguous,
            "provisional_threshold": CONFIDENCE_THRESHOLD,
            "ambiguity_margin": AMBIGUITY_MARGIN,
            "top_confidence": best_conf,
            "top_confidence_percentage": best_conf_pct,
            "confidence_gap_percentage": confidence_gap_pct,
            "runner_up_class": runner_up["class_name"] if runner_up else None,
            "runner_up_disease": runner_up["disease"] if runner_up else None,
            "runner_up_confidence_percentage": runner_up["confidence_percentage"] if runner_up else None,
            "advisory_reason": uncertainty_reason
        }

        # Quantitative Foliar Severity Assessment from Computer Vision Segmentation
        is_healthy = "healthy" in best_class.lower()
        severity_data = {
            "status": "quantified_foliar_segmentation",
            "is_healthy": is_healthy,
            "severity_level": foliar_features["severity_level"],
            "affected_percentage": 0.0 if is_healthy else foliar_features["total_diseased_percentage"],
            "healthy_percentage": foliar_features["healthy_percentage"],
            "chlorosis_percentage": foliar_features["chlorosis_percentage"],
            "necrosis_percentage": foliar_features["necrosis_percentage"],
            "bloom_percentage": foliar_features["bloom_percentage"],
            "rust_percentage": foliar_features["rust_percentage"],
            "target_ring_index": foliar_features["target_ring_index"],
            "lesion_cluster_count": foliar_features["lesion_cluster_count"],
            "max_lesion_percentage": foliar_features["max_lesion_percentage"]
        }

        # Disease Prevention & Management Guidance Lookup
        guidance_entry = disease_guidance.get(best_class)
        if guidance_entry:
            guidance_data = {
                "available": True,
                "disease_name": guidance_entry.get("disease_name", best_disease),
                "crop": guidance_entry.get("crop", resolved_prefix),
                "status": guidance_entry.get("status", "healthy" if is_healthy else "diseased"),
                "symptoms": guidance_entry.get("symptoms", ""),
                "causes": guidance_entry.get("causes", []),
                "prevention": guidance_entry.get("prevention", []),
                "management": guidance_entry.get("management", []),
                "when_to_seek_help": guidance_entry.get("when_to_seek_help", ""),
                "source_urls": guidance_entry.get("source_urls", [])
            }
        else:
            guidance_data = {
                "available": False,
                "message": f"Care tips are not available right now for '{best_class}'. Please ask a local farm advisor or garden center for help.",
                "status": "unavailable",
                "symptoms": "Details are not available for this specific leaf condition.",
                "causes": [],
                "prevention": [],
                "management": [],
                "when_to_seek_help": "Ask your local garden center or agricultural extension office to take a closer look at the plant.",
                "source_urls": []
            }

        return jsonify({
            "status": "success",
            "crop": crop_input,
            "resolved_crop": resolved_prefix,
            "predicted_class": best_class,
            "predicted_disease": best_disease,
            "confidence": best_conf,
            "confidence_percentage": best_conf_pct,
            "confidence_metric": "hybrid_consensus_score",
            "primary_diagnosis": primary_diagnosis,
            "top_predictions": top_predictions,
            "hybrid_rankings": ranked_hybrid,
            "ml_branch": {
                "top_class": ml_best["class_name"],
                "top_disease": ml_best["disease"],
                "confidence": ml_best["confidence"],
                "confidence_percentage": ml_best["confidence_percentage"],
                "raw_confidence": ml_best["raw_confidence"],
                "raw_confidence_percentage": ml_best["raw_confidence_percentage"],
                "tta_views_count": len(tta_views),
                "tta_mean_variance": tta_mean_variance,
                "candidates": crop_candidates
            },
            "heuristic_branch": {
                "top_class": heur_best["class_name"],
                "top_disease": heur_best["disease"],
                "score": heur_best["score"],
                "score_percentage": heur_best["score_percentage"],
                "foliar_features": foliar_features,
                "candidates": heur_candidates
            },
            "uncertainty": uncertainty_data,
            "severity": severity_data,
            "guidance": guidance_data,
            "diagnostics": {
                "mode": "dual_branch_consensus",
                "overall_top_class": global_top["class_name"],
                "overall_top_confidence_percentage": global_top["confidence_percentage"],
                "all_38_classes": ranked_all_38,
                "selected_crop_rankings": crop_candidates
            },
            "decision_explanation": primary_diagnosis["explanation"]
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Inference pipeline error: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=======================================================")
    print(f" CropCare AI Server running on http://localhost:{port}")
    print(f" Frontend: http://localhost:{port}/index.html")
    print(f" Detection: http://localhost:{port}/detection.html")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=True)
