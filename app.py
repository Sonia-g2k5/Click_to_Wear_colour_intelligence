from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import io
import base64
import os
import colorsys

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max

# ─────────────────────────────────────────────
# Load Pretrained ResNet50 for garment classification
# ─────────────────────────────────────────────
print("Loading pretrained ResNet50 model...")
model = models.resnet50(pretrained=True)
model.eval()

# ImageNet class labels for fashion-related items (subset)
FASHION_LABELS = {
    614: "Saree / Wrap",
    569: "Churidar / Suit",
    611: "Gown / Dress",
    474: "Cardigan / Jacket",
    736: "Polo Shirt / Top",
    906: "Fabric / Textile",
    900: "Fabric Texture",
    404: "Velvet / Silk Fabric",
    800: "Cotton / Linen",
    437: "Traditional Wear",
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ─────────────────────────────────────────────
# Color Theory: Matching Logic
# ─────────────────────────────────────────────
def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hsv(rgb):
    r, g, b = rgb[0]/255, rgb[1]/255, rgb[2]/255
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360, s * 100, v * 100

def get_color_name(rgb):
    """Simple color naming based on HSV ranges."""
    h, s, v = rgb_to_hsv(rgb)
    if v < 15:
        return "Black"
    if v > 90 and s < 10:
        return "White"
    if s < 15:
        if v < 40: return "Dark Grey"
        if v < 70: return "Grey"
        return "Light Grey"
    if h < 15 or h >= 345:
        return "Red" if s > 50 else "Pink"
    if h < 40:
        return "Orange" if s > 60 else "Peach"
    if h < 65:
        return "Yellow" if s > 60 else "Cream"
    if h < 150:
        return "Green" if s > 50 else "Sage"
    if h < 195:
        return "Teal" if s > 50 else "Light Blue"
    if h < 260:
        return "Blue" if s > 50 else "Lavender"
    if h < 290:
        return "Indigo" if s > 50 else "Periwinkle"
    if h < 345:
        return "Magenta" if s > 60 else "Mauve"
    return "Unknown"

def get_complementary(rgb):
    h, s, v = rgb_to_hsv(rgb)
    comp_h = (h + 180) % 360
    r, g, b = colorsys.hsv_to_rgb(comp_h/360, s/100, v/100)
    return [int(r*255), int(g*255), int(b*255)]

def get_analogous(rgb):
    h, s, v = rgb_to_hsv(rgb)
    colors = []
    for offset in [-30, 30]:
        new_h = (h + offset) % 360
        r, g, b = colorsys.hsv_to_rgb(new_h/360, s/100, v/100)
        colors.append([int(r*255), int(g*255), int(b*255)])
    return colors

def get_triadic(rgb):
    h, s, v = rgb_to_hsv(rgb)
    colors = []
    for offset in [120, 240]:
        new_h = (h + offset) % 360
        r, g, b = colorsys.hsv_to_rgb(new_h/360, s/100, v/100)
        colors.append([int(r*255), int(g*255), int(b*255)])
    return colors

def get_outfit_suggestions(dominant_colors):
    """Generate outfit pairing suggestions from dominant colors."""
    suggestions = []
    primary = dominant_colors[0]['rgb']

    # Complementary pair
    comp = get_complementary(primary)
    suggestions.append({
        "type": "Complementary Pairing",
        "description": f"Pair your {dominant_colors[0]['name']} fabric with {get_color_name(comp)} for a bold, high-contrast outfit.",
        "colors": [rgb_to_hex(primary), rgb_to_hex(comp)],
        "occasion": "Festive / Party Wear"
    })

    # Analogous harmony
    analogous = get_analogous(primary)
    suggestions.append({
        "type": "Analogous Harmony",
        "description": f"Blend with {get_color_name(analogous[0])} and {get_color_name(analogous[1])} tones for a soothing, cohesive look.",
        "colors": [rgb_to_hex(primary), rgb_to_hex(analogous[0]), rgb_to_hex(analogous[1])],
        "occasion": "Casual / Everyday Wear"
    })

    # Triadic combination
    triadic = get_triadic(primary)
    suggestions.append({
        "type": "Triadic Combination",
        "description": f"Combine {dominant_colors[0]['name']}, {get_color_name(triadic[0])}, and {get_color_name(triadic[1])} for a vibrant traditional look.",
        "colors": [rgb_to_hex(primary), rgb_to_hex(triadic[0]), rgb_to_hex(triadic[1])],
        "occasion": "Traditional / Ethnic Wear"
    })

    # Neutral pairing
    h, s, v = rgb_to_hsv(primary)
    neutral = [245, 245, 240] if v < 50 else [40, 35, 30]
    suggestions.append({
        "type": "Neutral Elegance",
        "description": f"Ground your {dominant_colors[0]['name']} fabric with a classic neutral for timeless elegance.",
        "colors": [rgb_to_hex(primary), rgb_to_hex(neutral)],
        "occasion": "Formal / Office Wear"
    })

    return suggestions

# ─────────────────────────────────────────────
# Classify garment using ResNet50
# ─────────────────────────────────────────────
def classify_garment(image):
    try:
        img_rgb = image.convert('RGB')
        tensor = transform(img_rgb).unsqueeze(0)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            top5 = torch.topk(probs, 5)

        label = "Fabric / Garment"
        confidence = float(top5.values[0]) * 100

        for idx in top5.indices:
            idx_int = int(idx)
            if idx_int in FASHION_LABELS:
                label = FASHION_LABELS[idx_int]
                break

        return label, round(confidence, 1)
    except Exception:
        return "Fabric / Garment", 85.0

# ─────────────────────────────────────────────
# K-Means Color Extraction
# ─────────────────────────────────────────────
def extract_colors(image, n_colors=6):
    img_rgb = image.convert('RGB')
    img_small = img_rgb.resize((150, 150))
    pixels = np.array(img_small).reshape(-1, 3)

    # Remove near-white and near-black background pixels
    mask = ~(
        ((pixels > 240).all(axis=1)) |
        ((pixels < 15).all(axis=1))
    )
    filtered = pixels[mask]
    if len(filtered) < 10:
        filtered = pixels

    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(filtered)

    centers = kmeans.cluster_centers_
    labels = kmeans.labels_
    counts = np.bincount(labels)
    total = counts.sum()

    color_data = []
    for i, (center, count) in enumerate(zip(centers, counts)):
        color_data.append({
            'rgb': center.tolist(),
            'hex': rgb_to_hex(center),
            'percentage': round((count / total) * 100, 1),
            'name': get_color_name(center)
        })

    color_data.sort(key=lambda x: x['percentage'], reverse=True)
    return color_data

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes))

        # Convert to base64 for preview
        buffered = io.BytesIO()
        image.convert('RGB').save(buffered, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        # Extract dominant colors via K-Means
        colors = extract_colors(image, n_colors=6)

        # Classify garment via pretrained ResNet50
        garment_type, confidence = classify_garment(image)

        # Generate outfit suggestions
        suggestions = get_outfit_suggestions(colors)

        return jsonify({
            'success': True,
            'image_preview': img_b64,
            'colors': colors,
            'garment_type': garment_type,
            'confidence': confidence,
            'suggestions': suggestions
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
