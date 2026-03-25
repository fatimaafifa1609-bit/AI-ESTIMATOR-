import cv2
import numpy as np
import os
import pickle
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ══════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════
LEGEND_CROPS_FOLDER = r"C:\Users\Yolo1\PDF-Extract-Kit\sliced_symbols_db"
OUTPUT_PKL          = "siamese_embeddings_augmented.pkl" # New robust DB
MODEL_PATH          = r"C:\Users\Yolo1\PDF-Extract-Kit\siamese_electrical_expert.pt" # Your trained model

# Model Params (Match your Siamese Training)
IMG_SIZE       = 105  # ✅ Match training size
EMBEDDING_DIM  = 128
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ══════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════
# SIAMESE MODEL (Same as Training)
# ══════════════════════════════════════════════════════════
class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        # Fix for Grayscale
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Fix for Dimensions
        self.resnet.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward_once(self, x): return self.resnet(x)
    def get_embedding(self, x): return self.forward_once(x)

# ══════════════════════════════════════════════════════════
# LOAD MODEL
# ══════════════════════════════════════════════════════════
print(f"⏳ Loading Trained Siamese Model...")
model = SiameseNet(EMBEDDING_DIM).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("✅ Model Loaded.")

# Transform (Grayscale + 105x105)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), # ✅ Fixed Size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def get_vector(img_bgr):
    """BGR image -> Siamese Vector"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    pil  = Image.fromarray(gray)
    t    = transform(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        vec = model.get_embedding(t).cpu().numpy().flatten()
    # L2 Normalize
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec

# ══════════════════════════════════════════════════════════
# AUGMENTATION FUNCTIONS
# ══════════════════════════════════════════════════════════
def thicken_lines(img_bgr, kernel_size=3):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inv  = cv2.bitwise_not(gray)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(inv, kernel, iterations=1)
    result = cv2.bitwise_not(dilated)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

def pixelate(img_bgr, factor=4):
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (max(8, w//factor), max(8, h//factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def get_all_augmentations(img_bgr):
    augs = []
    # 1. Original
    augs.append(img_bgr)
    # 2. Thick Lines (Most Important for you)
    augs.append(thicken_lines(img_bgr, 2))
    augs.append(thicken_lines(img_bgr, 3))
    augs.append(thicken_lines(img_bgr, 4))
    # 3. Pixelate + Thicken
    thick = thicken_lines(img_bgr, 3)
    augs.append(pixelate(thick, 3))
    
    return augs

# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════
def main():
    print(f"\n🚀 Building Augmented Database...")
    print(f"   Input: {LEGEND_CROPS_FOLDER}")
    print(f"   Output: {OUTPUT_PKL}\n")

    files = [f for f in os.listdir(LEGEND_CROPS_FOLDER) if f.lower().endswith(('.png', '.jpg'))]
    database = {}

    for idx, fname in enumerate(files):
        label = os.path.splitext(fname)[0]
        path  = os.path.join(LEGEND_CROPS_FOLDER, fname)
        img   = cv2.imread(path)
        
        if img is None: continue

        # Get Augmented Versions
        augmented_images = get_all_augmentations(img)
        
        # Extract Vectors for all versions
        vectors = []
        for aug_img in augmented_images:
            vectors.append(get_vector(aug_img))
        
        # Average them
        avg_vec = np.mean(vectors, axis=0)
        # Normalize again
        n = np.linalg.norm(avg_vec)
        avg_vec = avg_vec / n if n > 0 else avg_vec
        
        database[label] = avg_vec
        print(f"  [{idx+1}/{len(files)}] {label[:30]} - {len(vectors)} variants processed")

    with open(OUTPUT_PKL, 'wb') as f:
        pickle.dump(database, f)

    print(f"\n✅ DONE! Saved: {OUTPUT_PKL}")
    print("   Now run your testing script with this new PKL file.")

if __name__ == "__main__":
    main()