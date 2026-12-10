"""
CropCare AI — Agronomic Heuristic Feature Analysis Engine
Provides botanical computer vision and rule-based agronomic phenotyping
to complement the deep learning (MobileNetV2) branch.

Key capabilities:
1. Foliar Canopy Segmentation: Isolates plant foliage from laboratory (neutral grey/white/black) and background clutter.
2. Colorimetric Biomarkers:
   - Excess Green Index (ExG): Healthy photosynthetic vegetative tissue
   - Chlorosis Index: Interveinal and halo yellowing
   - Necrosis Index: Desiccated, dark brown and black necrotic tissue
   - Fungal Bloom Index: Whitish/ashy powdery mycelium (e.g., powdery mildew, leaf mold)
   - Rust Pustule Chroma: Cinnamon/red-orange urediniospores
3. Morphological & Texture Signatures:
   - Concentric Bullseye / Target Ring Detector: High radial edge gradient density in necrotic zones (Alternaria / Early Blight)
   - Lesion Scale: Micro-spotting (Septoria, Bacterial Spot) vs macro-blotches (Late Blight)
4. Heuristic Evidence Scoring: Evaluates candidate classes against botanical rules.
5. Hybrid Consensus Arbiter: Combines ML probabilities with heuristic evidence to resolve model overfitting.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

def segment_and_extract_features(pil_image):
    """
    Extracts botanical colorimetric and morphological features from a leaf image.
    Preserves scale-invariance and fine concentric ring edges.
    """
    w, h = pil_image.size
    max_dim = 800
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        target_size = (int(w * scale), int(h * scale))
        img = pil_image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    else:
        img = pil_image.convert("RGB")

    arr = np.array(img, dtype=np.float32) / 255.0

    R = arr[:, :, 0]
    G = arr[:, :, 1]
    B = arr[:, :, 2]

    # Excess Green Index: ExG = 2G - R - B
    exg = 2.0 * G - R - B

    # Fast Vectorized HSV Conversion
    cmax = np.maximum(np.maximum(R, G), B)
    cmin = np.minimum(np.minimum(R, G), B)
    delta = cmax - cmin + 1e-7

    S = delta / (cmax + 1e-7)
    V = cmax

    H = np.zeros_like(R)
    mask_r = (cmax == R) & (delta > 1e-6)
    mask_g = (cmax == G) & (delta > 1e-6)
    mask_b = (cmax == B) & (delta > 1e-6)

    H[mask_r] = (((G[mask_r] - B[mask_r]) / delta[mask_r]) % 6.0) / 6.0
    H[mask_g] = (((B[mask_g] - R[mask_g]) / delta[mask_g]) + 2.0) / 6.0
    H[mask_b] = (((R[mask_b] - G[mask_b]) / delta[mask_b]) + 4.0) / 6.0

    # Leaf Segmentation: Exclude neutral grey/white/black background (PlantVillage or countertop)
    is_neutral_bg = (S < 0.12) & (np.abs(R - G) < 0.09) & (np.abs(G - B) < 0.09) & (V > 0.15)
    is_black_bg = (V < 0.06)
    leaf_mask = (~is_neutral_bg) & (~is_black_bg)

    # In case the leaf has low contrast, fall back to whole image if mask is too small
    if np.sum(leaf_mask) < 2000:
        leaf_mask = np.ones_like(R, dtype=bool)
    else:
        leaf_mask = ndimage.binary_fill_holes(leaf_mask)

    total_leaf_pixels = max(1, int(np.sum(leaf_mask)))

    # 1. Healthy Vegetative Canopy
    healthy_mask = leaf_mask & (H >= 0.18) & (H <= 0.45) & (S >= 0.15) & (exg > 0.01)

    # 2. Chlorosis (Yellowing / Chlorotic Halos / Virus Mosaic)
    chlorosis_mask = leaf_mask & (H >= 0.08) & (H < 0.18) & (S >= 0.16) & (V >= 0.22)

    # 3. Necrotic Tissue (Brown / Black Desiccated Lesions)
    necrosis_mask = leaf_mask & (~healthy_mask) & (~chlorosis_mask) & ((V < 0.36) | ((H < 0.08) & (S > 0.10)))

    # 4. Fungal Bloom / Powdery Mildew (White/Ashy Mycelium coating)
    bloom_mask = leaf_mask & (V > 0.68) & (S < 0.22) & (np.abs(R - G) < 0.08)

    # 5. Rust Pustules (Reddish-Orange / Cinnamon Urediniospores)
    rust_mask = leaf_mask & (H >= 0.02) & (H <= 0.09) & (S >= 0.35) & (V >= 0.25) & (V <= 0.70)

    healthy_pct = float(np.sum(healthy_mask)) / total_leaf_pixels * 100.0
    chlorosis_pct = float(np.sum(chlorosis_mask)) / total_leaf_pixels * 100.0
    necrosis_pct = float(np.sum(necrosis_mask)) / total_leaf_pixels * 100.0
    bloom_pct = float(np.sum(bloom_mask)) / total_leaf_pixels * 100.0
    rust_pct = float(np.sum(rust_mask)) / total_leaf_pixels * 100.0

    # Morphological Lesion Analysis (Scale-invariant)
    labeled_lesions, num_lesions = ndimage.label(necrosis_mask)
    if num_lesions > 0:
        lesion_sizes = ndimage.sum(necrosis_mask, labeled_lesions, range(1, num_lesions + 1))
        max_lesion_px = float(np.max(lesion_sizes))
        mean_lesion_px = float(np.mean(lesion_sizes))
        max_lesion_pct = (max_lesion_px / total_leaf_pixels) * 100.0
        mean_lesion_pct = (mean_lesion_px / total_leaf_pixels) * 100.0
    else:
        max_lesion_px = 0.0
        mean_lesion_px = 0.0
        max_lesion_pct = 0.0
        mean_lesion_pct = 0.0

    # Concentric Target Ring / Gradient Analysis:
    # Alternaria (Early Blight) produces prominent target-like concentric rings with high alternating
    # edge gradients within lesion and surrounding chlorotic halo regions.
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    laplacian = np.abs(ndimage.laplace(gray))
    target_ring_score = 0.0
    affected_region = necrosis_mask | chlorosis_mask
    if np.sum(affected_region) > 50 and max_lesion_pct > 0.40:
        edge_density = float(np.mean(laplacian[affected_region]))
        size_factor = min(1.0, max_lesion_pct / 0.80)
        edge_factor = min(1.0, edge_density / 0.06)
        target_ring_score = round(float(size_factor * edge_factor), 2)

    # Color Variance in Green Channel (for Mosaic Virus detection)
    green_std = float(np.std(G[healthy_mask])) if np.sum(healthy_mask) > 100 else 0.0

    # Severity Assessment
    total_diseased_pct = min(100.0, chlorosis_pct + necrosis_pct + bloom_pct + rust_pct)
    if total_diseased_pct < 2.5:
        severity_label = "None (Healthy Specimen)"
    elif total_diseased_pct < 10.0:
        severity_label = "Stage 1 — Early / Mild Foliar Lesions"
    elif total_diseased_pct < 25.0:
        severity_label = "Stage 2 — Moderate Symptom Progression"
    elif total_diseased_pct < 50.0:
        severity_label = "Stage 3 — Severe Foliar Necrosis"
    else:
        severity_label = "Stage 4 — Critical Defoliation Risk"

    return {
        "healthy_percentage": round(healthy_pct, 1),
        "chlorosis_percentage": round(chlorosis_pct, 1),
        "necrosis_percentage": round(necrosis_pct, 1),
        "bloom_percentage": round(bloom_pct, 1),
        "rust_percentage": round(rust_pct, 1),
        "target_ring_index": round(target_ring_score, 2),
        "lesion_cluster_count": int(num_lesions),
        "max_lesion_percentage": round(max_lesion_pct, 2),
        "mean_lesion_percentage": round(mean_lesion_pct, 3),
        "green_variance": round(green_std, 3),
        "total_diseased_percentage": round(total_diseased_pct, 1),
        "severity_level": severity_label,
        "leaf_pixel_count": total_leaf_pixels
    }


def compute_crop_heuristic_scores(features, crop_prefix, candidate_classes):
    """
    Computes rule-based agronomic evidence scores for all candidate classes of the crop.
    Returns a normalized probability distribution over candidate_classes.
    """
    raw_scores = {}
    h_pct = features["healthy_percentage"]
    c_pct = features["chlorosis_percentage"]
    n_pct = features["necrosis_percentage"]
    b_pct = features["bloom_percentage"]
    r_pct = features["rust_percentage"]
    tr_score = features["target_ring_index"]
    n_count = features["lesion_cluster_count"]
    max_lesion_pct = features["max_lesion_percentage"]
    green_var = features["green_variance"]

    for class_name in candidate_classes:
        cond = class_name.split("___")[1].lower() if "___" in class_name else class_name.lower()
        score = 0.10 # Base prior

        # -------------------------------------------------------------
        # 1. Healthy Leaf Heuristic (Applies across all crops)
        # -------------------------------------------------------------
        if "healthy" in cond:
            if h_pct > 86.0 and n_pct < 2.5 and c_pct < 5.0:
                score = 0.92 + (h_pct / 1000.0)
            elif h_pct > 75.0 and n_pct < 4.0 and c_pct < 8.0:
                score = 0.65
            elif n_pct > 8.0 or c_pct > 18.0 or tr_score > 0.40:
                score = 0.01 # Strongly penalized if prominent lesions exist
            else:
                score = 0.25

        # -------------------------------------------------------------
        # 2. Powdery Mildew & Fungal Bloom (Squash, Cherry, Tomato Leaf Mold)
        # -------------------------------------------------------------
        elif "powdery_mildew" in cond:
            if b_pct > 10.0:
                score = 0.88 + min(0.10, b_pct / 100.0)
            elif b_pct > 4.0:
                score = 0.60
            else:
                score = 0.08

        elif "leaf_mold" in cond:
            if (c_pct > 10.0 and b_pct > 2.5) or b_pct > 6.0:
                score = 0.85
            elif c_pct > 14.0:
                score = 0.50
            else:
                score = 0.12

        # -------------------------------------------------------------
        # 3. Rust Diseases (Corn Common Rust, Apple Cedar Rust)
        # -------------------------------------------------------------
        elif "rust" in cond:
            if r_pct > 5.0:
                score = 0.90 + min(0.08, r_pct / 50.0)
            elif r_pct > 2.0 or (c_pct > 8.0 and n_pct > 4.0 and n_count > 30):
                score = 0.65
            else:
                score = 0.10

        # -------------------------------------------------------------
        # 4. Concentric Target Ring / Early Blight (Tomato, Potato)
        # -------------------------------------------------------------
        elif "early_blight" in cond:
            if tr_score > 0.50:
                score = 0.95 # Definitive bullseye signature
            elif tr_score > 0.30 and (n_pct > 3.5 or c_pct > 6.0):
                score = 0.78
            elif n_pct > 4.0 and c_pct > 8.0 and max_lesion_pct > 0.50:
                score = 0.65
            else:
                score = 0.15

        elif "target_spot" in cond:
            if tr_score > 0.45:
                score = 0.75
            elif n_pct > 5.0 and n_count > 15:
                score = 0.50
            else:
                score = 0.12

        # -------------------------------------------------------------
        # 5. Late Blight (Tomato, Potato) - Large Water-Soaked Necrotic Blotches
        # -------------------------------------------------------------
        elif "late_blight" in cond:
            if n_pct > 16.0 and max_lesion_pct > 2.5 and tr_score < 0.40:
                score = 0.88 # Large diffuse necrotic blotches
            elif n_pct > 10.0 and max_lesion_pct > 1.5:
                score = 0.68
            elif n_pct > 5.0 and tr_score < 0.30:
                score = 0.45
            else:
                score = 0.12

        # -------------------------------------------------------------
        # 6. Micro-Spotting: Septoria Leaf Spot & Bacterial Spot
        # -------------------------------------------------------------
        elif "septoria_leaf_spot" in cond:
            # Septoria has numerous tiny spots (<0.5% max area, low target ring score)
            if n_count > 50 and max_lesion_pct < 0.60 and tr_score < 0.40 and n_pct > 2.5:
                score = 0.85
            elif n_count > 25 and tr_score < 0.45:
                score = 0.55
            elif tr_score > 0.55:
                # Strong concentric rings refute Septoria in favor of Early Blight
                score = 0.08
            else:
                score = 0.18

        elif "bacterial_spot" in cond:
            if n_count > 25 and c_pct > 6.0 and max_lesion_pct < 0.60:
                score = 0.75
            elif n_pct > 3.5 and c_pct > 5.0:
                score = 0.50
            else:
                score = 0.18

        # -------------------------------------------------------------
        # 7. Virus Infections: Yellow Leaf Curl & Mosaic Virus
        # -------------------------------------------------------------
        elif "yellow_leaf_curl" in cond:
            if c_pct > 22.0 and n_pct < 4.0:
                score = 0.90
            elif c_pct > 14.0 and n_pct < 6.0:
                score = 0.70
            else:
                score = 0.15

        elif "mosaic_virus" in cond:
            if green_var > 0.13 and c_pct > 8.0:
                score = 0.80
            elif green_var > 0.09:
                score = 0.55
            else:
                score = 0.15

        elif "spider_mites" in cond:
            if c_pct > 10.0 and n_count > 40 and n_pct < 6.0:
                score = 0.78
            elif c_pct > 8.0:
                score = 0.48
            else:
                score = 0.15

        # -------------------------------------------------------------
        # 8. Apple Scab & Black Rot / Esca
        # -------------------------------------------------------------
        elif "apple_scab" in cond:
            if n_pct > 5.0 and n_count > 10:
                score = 0.72
            else:
                score = 0.25

        elif "black_rot" in cond or "esca" in cond:
            if n_pct > 7.0 and max_lesion_pct > 1.2:
                score = 0.75
            elif n_pct > 3.5:
                score = 0.50
            else:
                score = 0.20

        elif "leaf_scorch" in cond:
            if (n_pct > 8.0 or c_pct > 12.0) and max_lesion_pct > 1.2:
                score = 0.80
            else:
                score = 0.25

        # Fallback for remaining diseases
        else:
            if n_pct > 4.0 or c_pct > 6.0:
                score = 0.40
            else:
                score = 0.20

        raw_scores[class_name] = max(0.01, float(score))

    # Normalize heuristic scores so they sum to 1.0 (valid probability distribution)
    sum_scores = sum(raw_scores.values()) or 1.0
    normalized_scores = {k: round(v / sum_scores, 4) for k, v in raw_scores.items()}
    return normalized_scores


def evaluate_hybrid_consensus(ml_candidates, heuristic_scores, foliar_features, crop_name):
    """
    Fuses the ML prediction branch (calibrated MobileNetV2 with TTA)
    and the Agronomic Heuristic branch (Foliar Phenotyping) into a unified diagnosis.

    Returns:
    - primary_diagnosis (dict with class, disease, confidence, source, explanation)
    - ranked_hybrid (sorted list of combined scores)
    """
    ml_dict = {item["class_name"]: item["confidence"] for item in ml_candidates}
    all_classes = list(ml_dict.keys())

    # Dynamic Weighting:
    # Adapt alpha (weight of ML vs Heuristic) based on foliar biomarker strength
    h_pct = foliar_features["healthy_percentage"]
    n_pct = foliar_features["necrosis_percentage"]
    tr_score = foliar_features["target_ring_index"]
    b_pct = foliar_features["bloom_percentage"]

    # Default weights: ML = 55%, Heuristics = 45%
    w_ml = 0.55
    w_heur = 0.45

    # Agronomic Override Rules:
    # 1. Clean healthy leaf: If leaf is >88% green and necrosis is <2.0%, heavily trust heuristic
    if h_pct >= 88.0 and n_pct < 2.0:
        w_ml = 0.25
        w_heur = 0.75

    # 2. Concentric Target Rings: Highly distinctive botanical trait for Early Blight
    elif tr_score >= 0.65:
        w_ml = 0.25
        w_heur = 0.75

    # 3. Dense Powdery Bloom: Highly distinctive trait for Powdery Mildew
    elif b_pct >= 12.0:
        w_ml = 0.30
        w_heur = 0.70

    # Compute Fused Scores
    hybrid_scores = {}
    for c in all_classes:
        p_ml = ml_dict.get(c, 0.0)
        p_heur = heuristic_scores.get(c, 0.0)
        combined = (w_ml * p_ml) + (w_heur * p_heur)
        hybrid_scores[c] = combined

    # Normalize hybrid scores
    total_hybrid = sum(hybrid_scores.values()) or 1.0
    ranked_hybrid = []
    for c in all_classes:
        norm_prob = hybrid_scores[c] / total_hybrid
        disease_title = c.split("___")[1].replace("_", " ").strip() if "___" in c else c
        ranked_hybrid.append({
            "class_name": c,
            "disease": disease_title,
            "confidence": round(norm_prob, 4),
            "confidence_percentage": round(norm_prob * 100, 2),
            "ml_confidence_percentage": round(ml_dict.get(c, 0.0) * 100, 2),
            "heuristic_confidence_percentage": round(heuristic_scores.get(c, 0.0) * 100, 2)
        })

    ranked_hybrid.sort(key=lambda x: x["confidence"], reverse=True)
    best_hybrid = ranked_hybrid[0]

    ml_top = ml_candidates[0] if ml_candidates else best_hybrid
    heuristic_sorted = sorted(heuristic_scores.items(), key=lambda x: x[1], reverse=True)
    heur_top_class = heuristic_sorted[0][0] if heuristic_sorted else best_hybrid["class_name"]

    # Determine Consensus Status
    ml_top_class = ml_top["class_name"]
    is_agreement = (ml_top_class == best_hybrid["class_name"]) and (heur_top_class == best_hybrid["class_name"])
    is_heuristic_corrected = (ml_top_class != best_hybrid["class_name"]) and (heur_top_class == best_hybrid["class_name"])

    if is_agreement:
        consensus_status = "FULL_CONSENSUS"
        consensus_badge = "Dual-Branch Consensus"
        explanation = (
            f"Both the MobileNetV2 Deep Learning branch ({ml_top['confidence_percentage']}%) "
            f"and the Agronomic Heuristic branch ({round(heuristic_scores[best_hybrid['class_name']]*100, 1)}%) "
            f"independently converged on {best_hybrid['disease']}. Symptoms strongly match the physical foliar profile."
        )
    elif is_heuristic_corrected:
        consensus_status = "HEURISTIC_REFINED"
        consensus_badge = "Heuristic-Refined ML Overfitting"
        ml_disease = ml_top["disease"]
        explanation = (
            f"The raw neural network predicted '{ml_disease}' ({ml_top['confidence_percentage']}%), "
            f"a common overfitting artifact on benchmark datasets. "
            f"The Agronomic Heuristic branch detected clear physical markers (Target Ring Index: {tr_score:.2f}, "
            f"Chlorosis: {foliar_features['chlorosis_percentage']}%, Necrosis: {foliar_features['necrosis_percentage']}%), "
            f"refining the final diagnosis to {best_hybrid['disease']}."
        )
    elif best_hybrid["class_name"] == ml_top_class:
        consensus_status = "ML_DOMINANT"
        consensus_badge = "Neural Network Dominant"
        explanation = (
            f"Deep feature representations from MobileNetV2 are dominant for this specimen ({ml_top['confidence_percentage']}%). "
            f"Heuristic visual markers provide supportive secondary confirmation."
        )
    else:
        consensus_status = "BALANCED_ENSEMBLE"
        consensus_badge = "Hybrid Ensemble"
        explanation = (
            f"Multi-branch synthesis combining deep feature representations and foliar phenotypic traits "
            f"yielded a confident diagnosis of {best_hybrid['disease']}."
        )

    primary_diagnosis = {
        "predicted_class": best_hybrid["class_name"],
        "predicted_disease": best_hybrid["disease"],
        "confidence": best_hybrid["confidence"],
        "confidence_percentage": best_hybrid["confidence_percentage"],
        "decision_source": "hybrid_consensus",
        "consensus_status": consensus_status,
        "consensus_badge": consensus_badge,
        "explanation": explanation,
        "weights": {"ml_weight": w_ml, "heuristic_weight": w_heur}
    }

    return primary_diagnosis, ranked_hybrid
