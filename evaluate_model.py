"""
CropCare AI — Model Evaluation & Benchmarking Harness
Reproducible evaluation script for the 38-class MobileNetV2 Crop Disease Model.

Features:
- Validates model inference pipeline against any test dataset directory.
- Matches exact model preprocessing (224x224 RGB bilinear, MobileNetV2 preprocess_input).
- Computes per-class Precision, Recall, F1-Score, and Support.
- Calculates Macro and Weighted F1-scores, Overall Accuracy, and Confusion Matrix.
- Identifies and highlights top confusion pairs (e.g., Tomato Leaf Mold vs. Early Blight).
- Reports crop-stratified accuracy across all 14 crop host categories.
- Exports complete diagnostic results to evaluation_report.json.

Usage:
  python evaluate_model.py --data_dir /path/to/test_dataset
  python evaluate_model.py --self_test
"""

import os
import sys
import json
import argparse
from datetime import datetime
import numpy as np
from PIL import Image

# Suppress TensorFlow logging noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def load_class_names(classes_path):
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"Class names file not found: {classes_path}")
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)
    print(f"[Evaluation] Loaded {len(classes)} target class labels from '{os.path.basename(classes_path)}'.")
    return classes

def load_keras_model(model_path):
    import tensorflow as tf
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Keras model file not found: {model_path}")
    print(f"[Evaluation] Loading model from '{model_path}'...")
    model = tf.keras.models.load_model(model_path)
    print("[Evaluation] MobileNetV2 model successfully loaded.")
    return model

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Matches the exact inference preprocessing defined in app.py:
    1. Open via PIL and convert to RGB
    2. Resize to 224x224 using Bilinear interpolation
    3. Scale to [-1, 1] using MobileNetV2 preprocess_input
    """
    import tensorflow as tf
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return preprocessed

def collect_dataset_images(data_dir, class_names):
    """
    Walks a test directory where subdirectories are named matching the class labels.
    Returns: list of (file_path, class_index, class_name)
    """
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    samples = []
    missing_classes = []

    print(f"[Evaluation] Scanning test dataset directory: {data_dir}")
    for class_name in class_names:
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_folder):
            # Try matching without prefix or case-insensitive fallback
            matched = False
            for entry in os.listdir(data_dir):
                if entry.lower() == class_name.lower():
                    class_folder = os.path.join(data_dir, entry)
                    matched = True
                    break
            if not matched:
                missing_classes.append(class_name)
                continue

        valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for fname in os.listdir(class_folder):
            ext = os.path.splitext(fname)[1].lower()
            if ext in valid_exts:
                fpath = os.path.join(class_folder, fname)
                samples.append((fpath, class_to_idx[class_name], class_name))

    if missing_classes:
        print(f"[Evaluation] Note: {len(missing_classes)} classes had no folder in test directory.")
    print(f"[Evaluation] Found {len(samples)} total image specimens across {len(class_names) - len(missing_classes)} classes.")
    return samples

def compute_metrics(y_true, y_pred, class_names):
    """
    Computes precision, recall, f1-score, support, overall accuracy, and confusion matrix.
    Uses pure numpy/math to guarantee execution even if scikit-learn is not installed.
    """
    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            confusion[t, p] += 1

    per_class = []
    for i in range(num_classes):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp
        support = int(confusion[i, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class.append({
            "index": i,
            "class_name": class_names[i],
            "crop": class_names[i].split("___")[0] if "___" in class_names[i] else class_names[i],
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "support": support,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn)
        })

    # Overall metrics
    total_samples = len(y_true)
    correct_samples = sum(t == p for t, p in zip(y_true, y_pred))
    overall_accuracy = correct_samples / total_samples if total_samples > 0 else 0.0

    active_classes = [c for c in per_class if c["support"] > 0]
    macro_precision = np.mean([c["precision"] for c in active_classes]) if active_classes else 0.0
    macro_recall = np.mean([c["recall"] for c in active_classes]) if active_classes else 0.0
    macro_f1 = np.mean([c["f1_score"] for c in active_classes]) if active_classes else 0.0

    weighted_f1 = (
        sum(c["f1_score"] * c["support"] for c in active_classes) / total_samples
        if total_samples > 0 else 0.0
    )

    # Identify top confusion pairs
    confusion_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and confusion[i, j] > 0:
                confusion_pairs.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(confusion[i, j])
                })
    confusion_pairs.sort(key=lambda x: x["count"], reverse=True)

    # Crop-stratified accuracy
    crop_stats = {}
    for c in per_class:
        crop = c["crop"]
        crop_stats.setdefault(crop, {"tp": 0, "total": 0})
        crop_stats[crop]["tp"] += c["tp"]
        crop_stats[crop]["total"] += c["support"]

    crop_accuracy = {}
    for crop, data in crop_stats.items():
        acc = (data["tp"] / data["total"]) if data["total"] > 0 else 0.0
        crop_accuracy[crop] = {
            "accuracy": float(acc),
            "correct": data["tp"],
            "total_samples": data["total"]
        }

    return {
        "overall_accuracy": float(overall_accuracy),
        "total_samples": total_samples,
        "correct_samples": correct_samples,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "active_classes_count": len(active_classes),
        "per_class": per_class,
        "top_confusion_pairs": confusion_pairs[:10],
        "crop_stratified_accuracy": crop_accuracy,
        "confusion_matrix": confusion.tolist()
    }

def print_evaluation_summary(results):
    print("\n" + "=" * 80)
    print("                     CropCare AI — Evaluation Report                     ")
    print("=" * 80)
    print(f" Total Evaluated Specimens : {results['total_samples']}")
    print(f" Correct Predictions       : {results['correct_samples']}")
    print(f" Overall Accuracy          : {results['overall_accuracy'] * 100:.2f}%")
    print(f" Macro Precision           : {results['macro_precision'] * 100:.2f}%")
    print(f" Macro Recall              : {results['macro_recall'] * 100:.2f}%")
    print(f" Macro F1-Score            : {results['macro_f1'] * 100:.2f}%")
    print(f" Weighted F1-Score         : {results['weighted_f1'] * 100:.2f}%")
    print("-" * 80)

    print(" Crop-Stratified Accuracy Breakdown:")
    for crop, data in sorted(results["crop_stratified_accuracy"].items()):
        if data["total_samples"] > 0:
            print(f"   {crop:24s} : {data['accuracy'] * 100:6.2f}% ({data['correct']}/{data['total_samples']})")

    print("-" * 80)
    print(" Top Confusion Pairs (Model Confusion / Ambiguity):")
    if results["top_confusion_pairs"]:
        for pair in results["top_confusion_pairs"]:
            print(f"   True: {pair['true_class']:38s} -> Pred: {pair['predicted_class']:38s} ({pair['count']} misclassifications)")
    else:
        print("   No cross-class confusion pairs detected.")
    print("=" * 80 + "\n")

def run_self_test(model, class_names):
    """
    Quick self-test using available workspace image specimens.
    Verifies that the evaluation harness and preprocessing execute cleanly.
    """
    print("\n[Self-Test] Running verification on local test specimens...")
    sample_path = os.path.join(os.path.dirname(__file__), "assets", "images", "sample-leaf.jpg")
    if not os.path.exists(sample_path):
        print(f"[Self-Test] Warning: '{sample_path}' not found.")
        return

    # Preprocess and infer
    inp = preprocess_image(sample_path)
    pred_probs = model.predict(inp, verbose=0)[0]
    top_idx = int(np.argmax(pred_probs))
    conf = float(pred_probs[top_idx])

    print(f"  Specimen: '{os.path.basename(sample_path)}'")
    print(f"  Predicted Class Index : {top_idx} ({class_names[top_idx]})")
    print(f"  Confidence            : {conf * 100:.2f}%")
    print("  [Self-Test PASSED]: Evaluation pipeline and preprocessing are operational.\n")

def main():
    parser = argparse.ArgumentParser(description="CropCare AI 38-Class Model Evaluation Tool")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to evaluation test set directory containing class subfolders")
    parser.add_argument("--model_path", type=str, default="crop_disease_model.keras", help="Path to trained Keras model file")
    parser.add_argument("--classes_path", type=str, default="class_names.json", help="Path to class_names.json")
    parser.add_argument("--output_json", type=str, default="evaluation_report.json", help="Path to output JSON evaluation report")
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--self_test", action="store_true", help="Run self-test on local sample specimen")

    args = parser.parse_args()

    class_names = load_class_names(args.classes_path)
    model = load_keras_model(args.model_path)

    if args.self_test or args.data_dir is None:
        run_self_test(model, class_names)
        if args.data_dir is None:
            print("[Evaluation] Tip: To evaluate a full dataset split, run:")
            print("  python evaluate_model.py --data_dir /path/to/PlantVillage_test_split")
            return

    samples = collect_dataset_images(args.data_dir, class_names)
    if not samples:
        print("[Evaluation] Error: No valid image specimens found in the specified data directory.")
        sys.exit(1)

    y_true = []
    y_pred = []

    print(f"[Evaluation] Running inference over {len(samples)} specimens...")
    for idx, (fpath, true_idx, true_name) in enumerate(samples, 1):
        try:
            inp = preprocess_image(fpath)
            probs = model.predict(inp, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            y_true.append(true_idx)
            y_pred.append(pred_idx)

            if idx % 50 == 0 or idx == len(samples):
                print(f"  Progress: {idx}/{len(samples)} evaluated ({idx / len(samples) * 100:.1f}%)")
        except Exception as e:
            print(f"[Evaluation] Warning: Could not process '{fpath}': {e}")

    results = compute_metrics(y_true, y_pred, class_names)
    print_evaluation_summary(results)

    # Save detailed JSON report
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "model_path": args.model_path,
        "classes_count": len(class_names),
        "data_dir": args.data_dir,
        "metrics": {
            "overall_accuracy": results["overall_accuracy"],
            "macro_precision": results["macro_precision"],
            "macro_recall": results["macro_recall"],
            "macro_f1": results["macro_f1"],
            "weighted_f1": results["weighted_f1"],
            "total_samples": results["total_samples"],
            "correct_samples": results["correct_samples"]
        },
        "crop_stratified_accuracy": results["crop_stratified_accuracy"],
        "top_confusion_pairs": results["top_confusion_pairs"],
        "per_class": results["per_class"]
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"[Evaluation] Detailed evaluation report saved to '{args.output_json}'.")

if __name__ == "__main__":
    main()
