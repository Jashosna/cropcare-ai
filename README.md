# CropCare AI — Intelligent Crop Disease Diagnosis & Severity Assessment

> **Academic Capstone Project:** “Vision-Based Crop Disease Diagnosis and Quantitative Severity Assessment using Machine Learning”

CropCare AI is a clean, modern, and nature-inspired web interface and inference pipeline engineered to assist agricultural research in leaf-level pathogen identification and quantitative lesion severity estimation.

---

## 🌾 Design Philosophy

- **Aesthetic Direction:** Minimalist agricultural technology inspired by modern precision farming and sustainability brands.
- **Palette:**
  - Primary Forest Green: `#245C43`
  - Deep Green: `#173D2C`
  - Soft Sage: `#E8F0E7`
  - Warm Off-White Canvas: `#F8F8F3`
  - Muted Earth: `#C6A66B`
  - Dark Slate Text: `#202A23`
- **Typography:** Refined modern sans-serif (*Plus Jakarta Sans* & *Manrope* via Google Fonts).
- **Integrity First:** No fake probabilities, no fabricated diagnosis in the browser. Clear offline state when the ML server is disconnected.

---

## 📁 Repository Structure

```
cropcare-ai/
├── index.html                  # Landing page (Hero, Trust Strip, How It Works, Features, CTA, Footer)
├── detection.html              # Leaf diagnostic upload, validation, live preview, results & offline state
├── about.html                  # Research methodology, MobileNetV2 architecture, 38-class catalog, limitations
├── css/
│   └── styles.css              # Master responsive stylesheet & design system tokens
├── js/
│   ├── main.js                 # Sticky nav, responsive mobile drawer, smooth scrolling
│   └── detection.js            # Upload drag-and-drop, dimension inspection, client validation, API integration
├── assets/
│   └── images/
│       ├── hero-leaf.jpg       # Authentic macro crop leaf with dewdrops in field sunlight
│       ├── farm-field.jpg      # Precision agricultural crop rows
│       └── sample-leaf.jpg     # Botanical tomato specimen with early blight (for quick testing)
├── app.py                      # Flask API server interfacing crop_disease_model.keras & class_names.json
├── class_names.json            # 38 PlantVillage classes across 14 crop species
├── crop_disease_model.keras    # Trained MobileNetV2 Keras model
├── requirements.txt            # Python dependencies
└── README.md                   # Complete documentation
```

---

## 🚀 Running Locally

### Option 1: Preview the Frontend Immediately

You can preview the frontend with any static web server:

**Using Python:**
```powershell
cd C:\Users\purna\.gemini\antigravity-ide\scratch\cropcare-ai
python -m http.server 8000
```
Then open your browser at:
- **Home:** [http://localhost:8000/index.html](http://localhost:8000/index.html)
- **Detection Page:** [http://localhost:8000/detection.html](http://localhost:8000/detection.html)
- **About Page:** [http://localhost:8000/about.html](http://localhost:8000/about.html)

*(You can also directly double-click `index.html` to open it in your browser!)*

---

### Option 2: Run Full-Stack with the Real MobileNetV2 Model

To enable live neural network classification from your `crop_disease_model.keras` model:

1. **Install backend dependencies:**
   ```powershell
   pip install flask flask-cors tensorflow pillow numpy
   ```

2. **Start the Flask inference server:**
   ```powershell
   cd C:\Users\purna\.gemini\antigravity-ide\scratch\cropcare-ai
   python app.py
   ```

3. **Open the application:**
   - [http://localhost:5000](http://localhost:5000)

When `app.py` is running, clicking **"Analyze Image"** on `detection.html` sends the image to `POST /api/predict`, performs MobileNetV2 224×224 preprocessing, and displays the authentic diagnosis and top predictions in the interface!

---

## 🔬 Model & Dataset Specifications

| Property | Value |
|---|---|
| **Architecture** | MobileNetV2 (Inverted Residuals & Linear Bottlenecks) |
| **Input Dimensions** | 224 × 224 × 3 RGB |
| **Normalization** | MobileNetV2 `preprocess_input` (values scaled to `[-1, 1]`) |
| **Dataset** | PlantVillage Benchmark (54,306 laboratory images) |
| **Classes** | 38 classes across 14 crop species (26 diseased, 12 healthy) |
| **Host Species** | Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato |

---

## ⚖️ Academic Disclaimer

CropCare AI is developed as an academic machine learning research project. Predictions and severity estimations are informational and must not be used as certified agricultural or regulatory advice. Always consult local agricultural extension officers or plant pathology professionals before implementing chemical crop interventions.
