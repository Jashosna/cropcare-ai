# CropCare AI — Crop Disease Diagnosis & Leaf Health Checker

**Live Website:** [https://cropcare-ai-iuan.onrender.com](https://cropcare-ai-iuan.onrender.com)

- **Home:** [https://cropcare-ai-iuan.onrender.com/](https://cropcare-ai-iuan.onrender.com/)
- **Check a Leaf:** [https://cropcare-ai-iuan.onrender.com/detection.html](https://cropcare-ai-iuan.onrender.com/detection.html)
- **How It Works:** [https://cropcare-ai-iuan.onrender.com/about.html](https://cropcare-ai-iuan.onrender.com/about.html)

> *Note: Hosted on Render's free tier. If the site has had no visitors for 15 minutes, the first load automatically wakes the server up in ~30–60 seconds; subsequent checks run immediately.*

**CropCare AI** is a web application that checks crop leaf photographs for common plant diseases, estimates how much of the leaf is affected, and explains **signs, simple causes, prevention habits, and practical care steps** in plain, non-technical language.

The interface is intentionally split for both everyday users and technical reviewers:
- **Home & Leaf Checker (`index.html`, `detection.html`)**: Clean, plain-language experience for farmers, gardeners, and non-technical users.
- **How It Works (`about.html`)**: Combines a 3-step user guide with the full technical architecture, formulas, and 38-class dataset breakdown.

---

## Key Features & Latest Changes

- **User-Friendly UI (`index.html`, `detection.html`, `js/detection.js`)**:
  - Removed technical jargon from the main leaf-checking workflow (no raw neuron tables, tensor specs, or internal branch telemetry in the user view).
  - Simple 2-step check: **Pick Your Crop** (14 crops) -> **Upload a Leaf Photo** (or click **Try Sample**).
  - Plain-language leaf damage meter (**Healthy Green**, **Yellowing**, **Brown / Damaged**) with simple condition levels (*Healthy*, *Mild*, *Moderate*, *High*, *Very High*).
- **Plain-Language Causes & Preventions (`disease_guidance.json`)**:
  - Covers all **38 crop/condition classes** across **14 crops**.
  - Every entry includes easy-to-read **Signs to Look For**, **What Causes This** (`causes`), **How to Prevent It** (`prevention`), **What You Can Do Now** (`management`), **When to Ask a Local Expert**, and trusted extension links.
- **Lightweight TFLite Inference (`crop_disease_model.tflite` + `app.py`)**:
  - Converted the Keras model (`crop_disease_model.keras`, 9.74 MB) into `crop_disease_model.tflite` (8.66 MB) for fast, low-memory CPU inference via **`ai-edge-litert`** (`litert`), with automatic fallback to `tflite_runtime`, `tf.lite.Interpreter`, or full Keras.
  - Replaced `tf.keras.applications.mobilenet_v2.preprocess_input` with exact `[-1, 1]` scaling (`(batch / 127.5) - 1.0`) so Linux production servers run without importing full TensorFlow, fitting comfortably inside Render's 512 MB free tier.
  - Added thread-safe TFLite inference (`threading.Lock()`) for concurrent Gunicorn threads.
- **Cloud Deployment & Auto-Deploy (`Dockerfile`, `Procfile`, `requirements.txt`, `js/detection.js`)**:
  - Dynamic API origin detection in `js/detection.js` uses same-origin `/api/predict` when hosted live (Render / Flask / Docker) and falls back to `http://localhost:5000` only for `file://` or separate local dev ports (`5500`, `5501`, `3000`, `8000`, `8080`).
  - Configured `Dockerfile` (`python:3.11-slim`, memory-tuned `TF_ENABLE_ONEDNN_OPTS=0`, `OMP_NUM_THREADS=1`, `MALLOC_TRIM_THRESHOLD_=100000`, `gunicorn --workers 1 --threads 2 --timeout 180`), `Procfile`, `.dockerignore`, and `.gitignore`.

---

## Models & Analytical Engines Used

CropCare AI does not rely on a single raw neural network prediction alone. It uses **two independent evaluation branches** fused by a **consensus arbiter**, plus a **severity & uncertainty module**:

### 1. Deep Learning Model — MobileNetV2 (`crop_disease_model.tflite` / `crop_disease_model.keras`)
- **Architecture**: **MobileNetV2** convolutional neural network (~3.4M parameters; 8.66 MB `.tflite` and 9.74 MB `.keras`) using depthwise separable convolutions, inverted residual bottlenecks, and linear bottleneck projections.
- **Runtime Engine**:
  - Production (Linux): `ai-edge-litert` (`Interpreter` with XNNPACK CPU delegate).
  - Local fallback: `tflite_runtime`, `tf.lite.Interpreter`, or TensorFlow/Keras `load_model`.
- **Training Dataset**: **PlantVillage** benchmark dataset (54,000+ labeled leaf images) across **14 crop species** and **38 classes** (26 diseased/pest conditions + 12 healthy classes), mapped in `class_names.json`.
- **5-View Test-Time Augmentation (TTA)** in `app.py`:
  - Each uploaded photo is converted to RGB and evaluated across 5 spatial views: original, horizontal flip, vertical flip, 5% center crop, and 180° rotation.
  - Each view is resized to `224 × 224 × 3` (bilinear resampling) and scaled to `[-1, 1]` via `(batch / 127.5) - 1.0`.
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

## Application & Deployment Workflow

### 1. User Workflow (Website Experience)
1. **Home (`index.html`)**: User views a plain-language overview and clicks **Check a Leaf Now**.
2. **Pick Crop (`detection.html`)**: User selects 1 of 14 supported crops.
3. **Upload Photo**: User drops/uploads a leaf image (`JPG`, `PNG`, `WEBP`, up to `12 MB`) or clicks **Try Sample** to test with the built-in tomato leaf specimen.
4. **View Leaf Health Report**: Displays condition name, match certainty bar, uncertainty prompt (if needed), leaf damage meter (*Healthy Green*, *Yellowing*, *Brown / Damaged*), simple **Signs**, **Causes**, **Prevention**, **Care Tips**, **When to Ask a Local Expert**, and **Other Possibilities**.
5. **Learn More (`about.html`)**: Users or technical reviewers can read the 3-step guide, photo tips, supported crops, and full system architecture.

### 2. Backend Diagnostic Pipeline (`POST /api/predict`)

```text
[ Browser: detection.html + js/detection.js ]
   1. User picks crop (1 of 14) & uploads leaf image (JPG/PNG/WEBP, <= 12 MB)
   2. Client sends POST /api/predict (multipart/form-data: crop + file)
          │
          ▼
[ Flask + Gunicorn Backend: app.py ]
   3. Validates file & resolves crop -> matching indices in class_names.json
   4. Forks image into two parallel evaluation branches:
          ├──► Branch 1: 5-view TTA -> 224x224 [-1, 1] -> MobileNetV2 (crop_disease_model.tflite)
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

### 3. GitHub-to-Render Deployment Workflow

```text
[ Local Workspace ] ──(git push origin main)──► [ GitHub: Jashosna/cropcare-ai ]
                                                         │
                                              (Auto-triggered webhook)
                                                         ▼
                                                [ Render Docker Build ]
                                          - Base: python:3.11-slim
                                          - Installs requirements.txt (ai-edge-litert, scipy, gunicorn)
                                          - Runs: gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180 app:app
                                                         │
                                                         ▼
                                       [ Live App: https://cropcare-ai-iuan.onrender.com ]
```

### API Endpoints (`app.py`)
- `GET /` and `GET /<path>`: Serves static frontend pages (`index.html`, `detection.html`, `about.html`, `css/`, `js/`, `assets/`).
- `GET /api/health`: Returns server status, `model_loaded`, `model_backend` (`litert`, `tflite_runtime`, `tf_lite`, or `keras`), supported crops, and uncertainty thresholds.
- `POST /api/predict`: Accepts `file` and `crop` (`multipart/form-data`), runs the dual-branch pipeline, and returns prediction, severity, uncertainty, guidance, and diagnostic metadata.

---

## Repository Structure

```text
CropDiseaseDiagnosis/
├── index.html                   # User-friendly landing page
├── detection.html               # Clean 2-step Leaf Health Checker UI
├── about.html                   # "How It Works" page (3-step guide + full technical architecture)
├── css/
│   └── styles.css               # Design system & responsive stylesheet
├── js/
│   ├── main.js                  # Navigation, mobile drawer, scroll animations
│   └── detection.js             # Crop selection, photo upload, API integration, plain-language results
├── assets/
│   └── images/
│       ├── hero-leaf.jpg        # Landing page hero image
│       ├── farm-field.jpg       # Crop field photo for How It Works page
│       └── sample-leaf.jpg      # Built-in Tomato Early Blight sample photo
├── app.py                       # Flask server, TFLite/Keras inference, TTA, API endpoints
├── heuristics.py                # Foliar segmentation, colorimetric/ring features, hybrid consensus arbiter
├── evaluate_model.py            # CLI benchmarking script (Precision, Recall, F1, Confusion Matrix)
├── crop_disease_model.tflite    # Lightweight TFLite MobileNetV2 model (8.66 MB, primary runtime)
├── crop_disease_model.keras     # Original Keras MobileNetV2 model (9.74 MB, fallback & evaluation)
├── class_names.json             # 38 PlantVillage class labels across 14 crops
├── disease_guidance.json        # Plain-language signs, causes, prevention & care database (38 classes)
├── requirements.txt             # Python dependencies (Flask, ai-edge-litert on Linux, SciPy, Gunicorn)
├── Dockerfile                   # Production Docker setup (Python 3.11 + Gunicorn on $PORT/7860)
├── Procfile                     # Process command for PaaS hosting
├── .dockerignore                # Excludes cache & duplicate files from Docker image
├── .gitignore                   # Excludes cache & duplicate files from Git
└── PROJECT_DESCRIPTION.txt      # Detailed engineering documentation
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

## Deploying to the Cloud (Free on Render)

- **Live Deployment:** [https://cropcare-ai-iuan.onrender.com](https://cropcare-ai-iuan.onrender.com)
- **Setup Summary:**
  1. Connect `Jashosna/cropcare-ai` on [render.com](https://render.com) as a **Web Service**.
  2. Choose **Docker** runtime, `main` branch, and **Free** ($0/month, 512 MB RAM).
  3. Render automatically builds `Dockerfile` with `ai-edge-litert` and `crop_disease_model.tflite` (~8.66 MB) and serves both the frontend pages and `/api/predict` backend together.
  4. Note: Static-only hosts (**GitHub Pages**, **Netlify**) only serve static HTML/CSS/JS and cannot run the Python Flask API (`app.py`).

---

## Friendly Reminder & Disclaimer

CropCare AI is an informational plant-health helper built for educational and decision-support use. Predictions and leaf damage percentages are visual estimates and should not replace advice from a local agricultural extension officer or plant specialist before applying chemical treatments.
