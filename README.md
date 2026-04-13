# Click to Wear — AI Color Palette Suggester

## 📁 Project Structure
```
color_palette_app/
├── app.py                 ← Flask backend (K-Means + ResNet50)
├── requirements.txt       ← All dependencies
└── templates/
    └── index.html         ← Frontend UI
```

## ⚙️ Setup Instructions

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the app
```bash
python app.py
```

### Step 3 — Open browser
```
http://localhost:5000
```

---

## 🤖 AI Models Used

### 1. K-Means Clustering (sklearn)
- Extracts 6 dominant colors from any fabric/garment image
- Filters out near-white and near-black background pixels
- Returns color name, hex code, and percentage coverage

### 2. Pretrained ResNet50 (PyTorch / ImageNet)
- Classifies the type of garment uploaded
- No training needed — uses pretrained weights downloaded automatically
- Displays garment type + confidence score

### 3. Color Theory Engine (Custom)
- Generates 4 outfit pairing suggestions:
  - **Complementary** — bold, high-contrast combination
  - **Analogous** — soothing, cohesive look
  - **Triadic** — vibrant, traditional pairing
  - **Neutral Elegance** — timeless formal pairing
- Each suggestion includes occasion tag (Festive, Casual, Traditional, Formal)

---

## 🎯 How to Integrate into Your Existing Project
Add this as a new tab/route in your existing Flask app:
1. Copy `app.py` logic into your existing `app.py`
2. Copy `index.html` as a new template
3. Add a button in your main UI that links to `/palette` route
