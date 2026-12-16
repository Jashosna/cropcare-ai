---
title: CropCare AI
emoji: 🌿
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
---

# CropCare AI — Crop Disease Diagnosis & Leaf Health Checker

**CropCare AI** is a web application that checks crop leaf photographs for common plant diseases, estimates how much of the leaf is affected, and explains **signs, simple causes, prevention habits, and practical care steps** in plain, non-technical language.

The interface is intentionally split for both everyday users and technical reviewers:
- **Home & Leaf Checker (`index.html`, `detection.html`)**: Clean, plain-language experience for farmers, gardeners, and non-technical users.
- **How It Works (`about.html`)**: Combines a 3-step user guide with the full technical architecture, formulas, and 38-class dataset breakdown.

---

## Key Features & Latest Updates

- **User-Friendly UI (`index.html`, `detection.html`, `js/detection.js`)**:
  - Removed confusing technical jargon from the main leaf-checking workflow (no raw neuron tables, tensor specs, or internal branch telemetry in the user view).
  - Simple 2-step check: **Pick Your Crop** (14 crops) -> **Upload a Leaf Photo** (or click **Try Sample**).
  - Plain-language leaf damage meter (**Healthy Green**, **Yellowing**, **Brown / Damaged**) with simple condition levels (*Healthy*, *Mild*, *Moderate*, *High*, *Very High*).
- **Plain-Language Causes & Preventions (`disease_guidance.json`)**:
  - Covers all **38 crop/condition classes** across **14 crops**.
  - Every entry includes simple, easy-to-read **Signs to Look For**, **What Causes This** (`causes`), **How to Prevent It** (`prevention`), **What You Can Do Now** (`management`), **When to Ask a Local Expert**, and university extension reading links.
- **Dual-Branch Diagnostic Engine (`app.py` + `heuristics.py`)**:
  - Combines a **MobileNetV2** deep learning classifier (`crop_disease_model.keras`) with **NumPy/SciPy computer vision heuristics** via a dynamic **Hybrid Consensus Arbiter** to reduce laboratory dataset overfitting.
- **Production & Cloud Deployment Ready**:
  - Dynamic frontend API origin detection in `js/detection.js` (uses same-origin `/api/predict` when served by Flask/Docker, or `http://localhost:5000` for `file://` and local static dev servers).
  - Added `Dockerfile`, `Procfile`, `.dockerignore`, `.gitignore`, and updated `requirements.txt` (`scipy`, `gunicorn`).

---

## Models & Analytical Engines Used

CropCare AI does not rely on a single raw neural network prediction alone. It uses **two independent evaluation branches** fused by a **consensus arbiter**, plus a **severity & uncertainty module**:

### 1. Deep Learning Model — MobileNetV2 (`crop_disease_model.keras`)
- **Architecture**: **MobileNetV2** convolutional neural network (~3.4M parameters, 9.74 MB `.keras` file) using depthwise separable convolutions, inverted residual bottlenecks, and linear bottleneck projections.
- **Training Dataset**: **PlantVillage** benchmark dataset (54,000+ labeled leaf images) across **14 crop species** and **38 classes** (26 diseased/pest conditions + 12 healthy classes), mapped in `class_names.json`.
- **5-View Test-Time Augmentation (TTA)** in `app.py`:
  - Each uploaded photo is converted to RGB and evaluated across 5 spatial views: original, horizontal flip, vertical flip, 5% center crop, and 180° rotation.
  - Each view is resized to `224 × 224 × 3` (bilinear resampling) and scaled to `[-1, 1]` using `tf.keras.applications.mobilenet_v2.preprocess_input`.
  - Predictions are averaged across all 5 views, and mean spatial standard deviation (`tta_mean_variance`) is computed.
- **Crop-Scoped Softmax Temperature Calibration**:
  - Candidate output indices are filtered to the user's selected crop (resolved via `CROP_ALIASES` / `resolve_crop()` in `app.py`).
  - Softmax temperature scaling (`T = 1.40`) softens overconfident probabilities into calibrated per-crop scores.

### 2. Agronomic Computer Vision Heuristics (`heuristics.py`)
- **Purpose**: Guards against background shortcuts and laboratory overfitting by measuring physical leaf biomarkers using **NumPy**, **Pillow**, and **SciPy (`scipy.ndimage`)**.
- **Foliar Canopy Segmentation (`segment_and_extract_features`)**:
  - Separates leaf pixels from neutral grey, white, or black backgrounds in HSV color space and fills interior holes with `ndimage.binary_fill_holes`.
- **Colorimetric Biomarkers**:
  - **Healthy Vegetative Canopy**: Excess Green Index (`ExG = 2G - R - B`) + green hue range.
  - **Chlorosis**: Yellowing / viral mosaic / halo tissue.
  - **Necrosis**: Dark brown or black damaged lesions.
  - **Fungal Bloom**: White/ashy powdery coating (e.g., Powdery Mildew, Leaf Mold).
  - **Rust Pustules**: Cinnamon/orange spore regions.
- **Morphology & Concentric Target Ring Detection**:
  - Computes 2D Laplacian edge gradients (`ndimage.laplace`) inside affected leaf regions to produce a **Target Ring Index** (`0.00–1.00`) that identifies bullseye rings typical of Early Blight.
  - Labels and counts connected necrotic lesion clusters (`ndimage.label`) to distinguish micro-spotting (e.g., Septoria, Bacterial Spot) from large blotches (e.g., Late Blight).
- **Rule-Based Scoring (`compute_crop_heuristic_scores`)**:
  - Converts extracted biomarkers into normalized candidate probabilities for all classes belonging to the selected crop.

### 3. Dynamic Hybrid Consensus Arbiter (`evaluate_hybrid_consensus` in `heuristics.py`)
- Fuses **Branch 1** (calibrated MobileNetV2 probabilities) and **Branch 2** (heuristic scores):
  - **Default fusion weights**: `55% ML` + `45% Heuristics`.
  - **Adaptive agronomic overrides**:
    - Pristine healthy leaf (`healthy_percentage >= 88.0%` and `necrosis_percentage < 2.0%`): shifts to `25% ML` + `75% Heuristics`.
    - Strong concentric target rings (`target_ring_index >= 0.65`): shifts to `25% ML` + `75% Heuristics`.
    - Dense powdery bloom (`bloom_percentage >= 12.0%`): shifts to `30% ML` + `70% Heuristics`.
- Outputs the final ranked candidates, consensus status (`FULL_CONSENSUS`, `HEURISTIC_REFINED`, `ML_DOMINANT`, or `BALANCED_ENSEMBLE`), and decision summary.

### 4. Quantitative Severity & Uncertainty Screening (`app.py` + `heuristics.py`)
- **Severity Formula**:
  ```text
  Severity (%) = ( Chlorosis + Necrosis + Fungal Bloom + Rust Area / Total Leaf Surface Area ) × 100
  ```
  Internally categorized into 5 stages (`None < 2.5%`, `Stage 1 Mild < 10%`, `Stage 2 Moderate < 25%`, `Stage 3 Severe < 50%`, `Stage 4 Critical >= 50%`) and displayed on the UI in simple words (*Healthy*, *Mild*, *Moderate*, *High*, *Very High*).
- **Uncertainty Screening**:
  - Flags predictions when top confidence `< 50%` (`CONFIDENCE_THRESHOLD = 0.50`) or when the gap between #1 and #2 candidates `< 10%` (`AMBIGUITY_MARGIN = 0.10`), showing a friendly prompt advising a clearer photo or local expert check.

---

## How Everything Connects (End-to-End Flow)

```text
[ Browser: detection.html + js/detection.js ]
   1. User picks crop (1 of 14) & uploads leaf image (JPG/PNG/WEBP, <= 12 MB)
   2. Client sends POST /api/predict (multipart/form-data: crop + file)
          │
          ▼
[ Flask Backend: app.py ]
   3. Validates file & resolves crop -> matching indices in class_names.json
   4. Forks image into two parallel evaluation branches:
          ├──► Branch 1: 5-view TTA -> 224x224 [-1, 1] -> MobileNetV2 (crop_disease_model.keras)
          │               -> crop-scoped Softmax calibration (T = 1.40)
          └──► Branch 2: HSV segmentation + ExG/Chlorosis/Necrosis/Bloom/Rust + Laplacian rings
                          -> heuristic scores (heuristics.py)
   5. Hybrid Consensus Arbiter fuses Branch 1 & Branch 2 -> final predicted_class
   6. Computes severity metrics + uncertainty flags
   7. Looks up plain-language symptoms, causes, prevention, & care in disease_guidance.json
          │
          ▼
[ JSON Response -> Browser UI ]
   8. js/detection.js renders:
        - Condition name & match certainty bar
        - Uncertainty notice (if low confidence or close runner-up)
        - Visual leaf damage bar & simple severity level
        - Plain-language Signs, Causes, Prevention, Care Tips & Expert Help
        - Other Possibilities (when crop has multiple classes)
```

### API Endpoints (`app.py`)
- `GET /` and `GET /<path>`: Serves static frontend pages (`index.html`, `detection.html`, `about.html`, `css/`, `js/`, `assets/`).
- `GET /api/health`: Returns server status, whether `crop_disease_model.keras` and `disease_guidance.json` are loaded, supported crops, and uncertainty thresholds.
- `POST /api/predict`: Accepts `file` and `crop` (`multipart/form-data`), runs the dual-branch pipeline, and returns prediction, severity, uncertainty, guidance, and diagnostic metadata.

---

## Repository Structure

```text
CropDiseaseDiagnosis/
├── index.html                  # User-friendly landing page
├── detection.html              # Clean 2-step Leaf Health Checker UI
├── about.html                  # "How It Works" page (3-step guide + full technical architecture)
├── css/
│   └── styles.css              # Design system & responsive stylesheet
├── js/
│   ├── main.js                 # Navigation, mobile drawer, scroll animations
│   └── detection.js            # Crop selection, photo upload, API integration, plain-language results
├── assets/
│   └── images/
│       ├── hero-leaf.jpg       # Landing page hero image
│       ├── farm-field.jpg      # Crop field photo for How It Works page
│       └── sample-leaf.jpg     # Built-in Tomato Early Blight sample photo
├── app.py                      # Flask server, TTA + MobileNetV2 inference, API endpoints
├── heuristics.py               # Foliar segmentation, colorimetric/ring features, hybrid consensus arbiter
├── evaluate_model.py           # CLI benchmarking script (Precision, Recall, F1, Confusion Matrix)
├── crop_disease_model.keras    # Trained MobileNetV2 Keras model (38 classes)
├── class_names.json            # 38 PlantVillage class labels across 14 crops
├── disease_guidance.json       # Plain-language signs, causes, prevention & care database (38 classes)
├── requirements.txt            # Python dependencies (Flask, TensorFlow, SciPy, Gunicorn, etc.)
├── Dockerfile                  # Production Docker setup (Python 3.11 + Gunicorn on port 7860/$PORT)
├── Procfile                    # Process command for PaaS hosting (Render / Railway)
├── .dockerignore               # Excludes cache & duplicate files from Docker image
├── .gitignore                  # Excludes cache & duplicate files from Git
└── PROJECT_DESCRIPTION.txt     # Detailed engineering documentation
```

---

## Supported Crops (14 Crops, 38 Classes)

| Crop | Supported Checks |
|---|---|
| **Apple** (4) | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** (1) | Healthy |
| **Cherry** (2) | Powdery Mildew, Healthy |
| **Corn (Maize)** (4) | Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| **Grape** (4) | Black Rot, Esca (Black Measles), Grape Leaf Blight, Healthy |
| **Orange** (1) | Citrus Greening (Huanglongbing) |
| **Peach** (2) | Bacterial Spot, Healthy |
| **Bell Pepper** (2) | Bacterial Spot, Healthy |
| **Potato** (3) | Early Blight, Late Blight, Healthy |
| **Raspberry** (1) | Healthy |
| **Soybean** (1) | Healthy |
| **Squash** (1) | Powdery Mildew |
| **Strawberry** (2) | Leaf Scorch, Healthy |
| **Tomato** (10) | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## Running Locally

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Start the Flask server:**
   ```powershell
   python app.py
   ```
3. **Open in your browser:**
   - Home: `http://localhost:5000/`
   - Check a Leaf: `http://localhost:5000/detection.html`
   - How It Works: `http://localhost:5000/about.html`

### Optional: Evaluate Model Accuracy
```powershell
python evaluate_model.py --self_test
# Or against a test dataset folder:
python evaluate_model.py --data_dir "C:\path\to\PlantVillage_test" --output_json evaluation_report.json
```

---

## Deploying to the Cloud

Because this app runs **Python + TensorFlow (`app.py`)**, static-only hosts (**GitHub Pages**, **Netlify**, **Vercel**) cannot run the `.keras` ML backend by themselves. Use one of the Python/Docker hosting setups below:

1. **Hugging Face Spaces (Free Tier — 16 GB RAM, Recommended for Free Hosting)**
   - Create a **Docker (Blank)** Space on [huggingface.co/new-space](https://huggingface.co/new-space).
   - Add the Hugging Face YAML metadata block (`sdk: docker`, `app_port: 7860`) to the top of `README.md` if deploying directly to a Space, and push the repo; Hugging Face builds `Dockerfile` automatically.
2. **Railway / Render (Connect directly to GitHub)**
   - Connect the GitHub repository (`Dockerfile` and `Procfile` are already configured with `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120 app:app`).
   - *Note:* Render's free 512 MB RAM instance may run out of memory loading TensorFlow; Railway or Hugging Face Spaces provides sufficient RAM.

---

## Friendly Reminder & Disclaimer

CropCare AI is an informational plant-health helper built for educational and decision-support use. Predictions and leaf damage percentages are visual estimates and should not replace advice from a local agricultural extension officer or plant specialist before applying chemical treatments.
