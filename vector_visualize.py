import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
import cv2
import numpy as np

# --- OpenMP Fix ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 1. Configuration
QUERY_DIR = r"C:\Users\Yolo1\PDF-Extract-Kit\AI_Enhanced_128"
REF_DIR = r"C:\Users\Yolo1\PDF-Extract-Kit\Reference_Augmented_Complete"
OUTPUT_DIR = "Dino_Comparisons" 
MODEL_PATH = "dino_finetuned.pth"
LABEL_MAP_PATH = "label_map.json"
CONFIDENCE_THRESHOLD = 0.60  # <--- THRESHOLD ADDED (60%)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# 2. Load Model & Label Map
# Label Map Load
with open(LABEL_MAP_PATH, 'r') as f:
    label_map = json.load(f)
# Reverse map: {0: 'GROUND', 1: 'DUPLEX', ...}
idx_to_label = {v: k for k, v in label_map.items()}

print("⏳ Loading Trained Model...")
# DINO Load
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
dino_model.to(device)
dino_model.eval()

# Classifier Load
num_classes = len(idx_to_label)
classifier = nn.Linear(384, num_classes)
classifier.load_state_dict(torch.load(MODEL_PATH))
classifier.to(device)
classifier.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=0.5, std=0.5),
])

# 3. Build Quick Lookup for Reference Images
# (Label -> Path of one reference image)
label_to_ref_path = {}
print("📂 Scanning Reference Directory...")
if os.path.exists(REF_DIR):
    for file in os.listdir(REF_DIR):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            label = file.split('_')[0]
            if label not in label_to_ref_path:
                label_to_ref_path[label] = os.path.join(REF_DIR, file)
else:
    print(f"⚠️ Reference directory not found: {REF_DIR}")

# 4. Prediction Function
def predict_label(img_tensor):
    with torch.no_grad():
        features = dino_model(img_tensor)
        outputs = classifier(features)
        _, predicted_idx = torch.max(outputs, 1)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence = probs[0][predicted_idx].item()
        label = idx_to_label[predicted_idx.item()]
    return label, confidence

# 5. Process and Save
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("🚀 Generating Comparisons...")
query_files = [f for f in os.listdir(QUERY_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for file in query_files:
    query_path = os.path.join(QUERY_DIR, file)
    
    # Load & Predict
    img_pil = Image.open(query_path).convert('RGB')
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    label, conf = predict_label(img_tensor)
    
    # --- THRESHOLD LOGIC START ---
    if conf < CONFIDENCE_THRESHOLD:
        display_label = "UNKNOWN"
        text_color = (0, 0, 255) # Red for Unknown
    else:
        display_label = label
        text_color = (0, 0, 0)   # Black for Confident
    # --- THRESHOLD LOGIC END ---
    
    # Get Reference Image
    # Hum 'label' (predicted label) ko use karke reference dekhenge taake pata chale ki model confuse kyun hua
    ref_path = label_to_ref_path.get(label) 
    
    if ref_path:
        img_q = cv2.imread(query_path)
        img_r = cv2.imread(ref_path)
        
        if img_q is None or img_r is None:
            print(f"⚠️ Could not read image: {file}")
            continue

        # Resize for display (Side by Side)
        h, w = 200, 200
        img_q_res = cv2.resize(img_q, (w, h))
        img_r_res = cv2.resize(img_r, (w, h))
        
        # Combine Images
        combined = np.hstack((img_q_res, img_r_res))
        
        # Add Text (Label & Confidence)
        # Agar Unknown hai, toh predicted label bhi show kar rahe hain reference ke sath
        if display_label == "UNKNOWN":
            text = f"{display_label} ({label}) | Conf: {conf:.2f}"
        else:
            text = f"{display_label} | Conf: {conf:.2f}"
            
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(combined, (0, 0), (tw + 10, th + 10), (255, 255, 255), -1)
        cv2.putText(combined, text, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        # Save Image
        out_path = os.path.join(OUTPUT_DIR, f"{display_label}_{file}")
        cv2.imwrite(out_path, combined)
    else:
        print(f"⚠️ No reference found for label: {label}")

print(f"✅ Done! Check folder: {OUTPUT_DIR}")
print("⚠️ Note: Images labeled 'UNKNOWN' have confidence < 60%.")