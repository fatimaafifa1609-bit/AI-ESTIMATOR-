import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
import cv2
import numpy as np
import faiss
import pickle

# --- OpenMP Fix ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 1. Configuration
QUERY_DIR = r"C:\Users\Yolo1\PDF-Extract-Kit\AI_Enhanced_128"
REF_DIR = r"C:\Users\Yolo1\PDF-Extract-Kit\Reference_Augmented_Complete"
OUTPUT_FOLDER = "Hybrid_Comparisons"

# Files
MODEL_PATH = "dino_finetuned.pth"
LABEL_MAP_PATH = "label_map.json"
INDEX_FILE = "dino_index.faiss" # Ensure Cosine wala index available hai
METADATA_FILE = "dino_metadata.pkl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# --- 2. Load Everything ---
print("⏳ Loading All Models (DINO + Classifier + FAISS)...")

# 1. DINO
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
dino_model.to(device)
dino_model.eval()

# 2. Classifier
with open(LABEL_MAP_PATH, 'r') as f:
    label_map = json.load(f)
idx_to_label = {v: k for k, v in label_map.items()}

num_classes = len(idx_to_label)
classifier = nn.Linear(384, num_classes)
classifier.load_state_dict(torch.load(MODEL_PATH))
classifier.to(device)
classifier.eval()

# 3. FAISS
index = faiss.read_index(INDEX_FILE)
with open(METADATA_FILE, 'rb') as f:
    ref_paths = pickle.load(f)

# 4. Reference Lookup (Label -> Path)
label_to_ref_path = {}
if os.path.exists(REF_DIR):
    for file in os.listdir(REF_DIR):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            label = file.split('_')[0]
            if label not in label_to_ref_path:
                label_to_ref_path[label] = os.path.join(REF_DIR, file)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=0.5, std=0.5),
])

def get_hybrid_prediction(img_tensor):
    # --- Step 1: Classifier Prediction ---
    with torch.no_grad():
        features = dino_model(img_tensor)
        outputs = classifier(features)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        cls_conf, cls_pred_idx = torch.max(probs, 1)
        cls_label = idx_to_label[cls_pred_idx.item()]

    # --- Step 2: FAISS Search ---
    # Feature ko normalize karna zaroori hai FAISS IP ke liye
    vec = features.flatten().cpu().numpy()
    vec = np.array([vec]).astype('float32')
    faiss.normalize_L2(vec)
    
    D, I = index.search(vec, k=3) # Top 3 neighbors
    
    # FAISS ka Top 1 label nikalo
    faiss_idx = I[0][0]
    faiss_score = D[0][0]
    
    if faiss_idx < len(ref_paths):
        faiss_path = ref_paths[faiss_idx]
        faiss_label = os.path.basename(faiss_path).split('_')[0]
    else:
        faiss_label = "ERROR"

    # --- Step 3: Decision Logic ---
    final_label = "UNKNOWN"
    method_used = ""
    confidence = 0.0
    
    # Logic A: Classifier kaafi sure hai
    if cls_conf.item() > 0.80:
        final_label = cls_label
        confidence = cls_conf.item()
        method_used = "CLF"
        
    # Logic B: Classifier confuse hai, FAISS check karo
    else:
        # Agar FAISS ka score zyada strong hai
        if faiss_score > 0.60:
            final_label = faiss_label
            confidence = faiss_score
            method_used = "FAISS"
        else:
            # Dono confuse hain
            final_label = "UNKNOWN"
            confidence = 0.0
            method_used = "FAIL"
            
    return cls_label, cls_conf.item(), faiss_label, faiss_score, final_label, method_used

# --- 4. Run Hybrid Comparison ---
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

print(f"🚀 Generating HYBRID Comparisons in: {OUTPUT_FOLDER}")
query_files = [f for f in os.listdir(QUERY_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for file in query_files:
    query_path = os.path.join(QUERY_DIR, file)
    
    img_pil = Image.open(query_path).convert('RGB')
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # Hybrid Predict
    cls_l, cls_c, faiss_l, faiss_s, final_l, method = get_hybrid_prediction(img_tensor)
    
    # Visual Setup
    img_q = cv2.imread(query_path)
    
    # Reference image select karein (Final Label ke hisaab se)
    ref_path = label_to_ref_path.get(final_l)
    
    # Agar final label Unknown hai, toh Classifier wali ref image dikhayenge taake user ko idea mile
    if final_l == "UNKNOWN":
        ref_path = label_to_ref_path.get(cls_l)
    
    if ref_path and img_q is not None:
        img_r = cv2.imread(ref_path)
        
        # Resize
        h, w = 200, 200
        img_q_res = cv2.resize(img_q, (w, h))
        img_r_res = cv2.resize(img_r, (w, h))
        
        combined = np.hstack((img_q_res, img_r_res))
        
        # Text Logic
        if method == "CLF":
            text = f"{final_l} ({method} {cls_c:.2f})"
            col = (0, 0, 0) # Black
        elif method == "FAISS":
            text = f"{final_l} ({method} {faiss_s:.2f})"
            col = (255, 0, 0) # Blue
        else: # FAIL / UNKNOWN
            text = f"{final_l} (CLS:{cls_l} {cls_c:.1f} | FAISS:{faiss_l} {faiss_s:.1f})"
            col = (0, 0, 255) # Red
            
        # Draw
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(combined, (0, 0), (tw + 10, th + 10), (255, 255, 255), -1)
        cv2.putText(combined, text, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        
        # Save
        out_path = os.path.join(OUTPUT_FOLDER, f"{final_l}_{file}")
        cv2.imwrite(out_path, combined)

print(f"✅ Done! Check folder: {OUTPUT_FOLDER}")
print("Legend: CLF=Trained Model, FAISS=Similarity Search, FAIL=Both Confused")