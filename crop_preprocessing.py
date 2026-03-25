"""
LEGEND DATABASE REBUILDER
==========================
Problem: Legend crops raw the, drawings preprocessed the
         → ResNet18 ne dono ko alag dekha → vectors mismatch

Fix: Legend crops pe SAME preprocessing lagao jo drawings pe lagi thi
     Phir vectors rebuild karo → PKL save karo
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import pickle

# ══════════════════════════════════════════════════════════════════════
# ❗ CONFIGURE
# ══════════════════════════════════════════════════════════════════════
LEGEND_CROPS_FOLDER = r"C:\Users\Yolo1\PDF-Extract-Kit\sliced_symbols_db"
OUTPUT_PKL          = "vector_database_preprocessed.pkl"   # New DB

# ══════════════════════════════════════════════════════════════════════
# SAME PREPROCESSING AS DRAWINGS
# (bilkul wahi code jo aapne drawings pe use kiya)
# ══════════════════════════════════════════════════════════════════════
def enhanced_preprocess(img_path):
    """
    EXACT same preprocessing jo drawings pe lagi thi
    Taake legend vectors aur drawing vectors same space mein hon
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"  ❌ Could not read: {img_path}")
        return None

    try:
        # 1. Denoise
        denoised = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

        # 2. Adaptive threshold
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15, 3
        )

        # 3. Morphological ops
        kernel_line  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary       = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_line)
        kernel_noise = np.ones((2, 2), np.uint8)
        binary       = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_noise)

        # 4. Sharpen
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        binary = cv2.filter2D(binary, -1, kernel_sharpen)

        # 5. Pure B&W
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

        # 6. RGB (ResNet expects 3 channels)
        rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        return rgb

    except Exception as e:
        print(f"  ❌ Error preprocessing {img_path}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════
# AUGMENTATION — 1 image → multiple rotations
# (taake rotated symbols bhi match hon)
# ══════════════════════════════════════════════════════════════════════
def get_augmentations(cv2_img):
    """Same symbol — different rotations/flips"""
    augmented = []
    h, w = cv2_img.shape[:2]

    # Original
    augmented.append(cv2_img)

    # Rotations
    for angle in [90, 180, 270]:
        M      = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        rotated = cv2.warpAffine(cv2_img, M, (w, h),
                                 borderValue=(255, 255, 255))
        augmented.append(rotated)

    # Horizontal flip
    augmented.append(cv2.flip(cv2_img, 1))

    # Vertical flip
    augmented.append(cv2.flip(cv2_img, 0))

    return augmented


# ══════════════════════════════════════════════════════════════════════
# RESNET18 SETUP
# ══════════════════════════════════════════════════════════════════════
preprocess_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def l2_normalize(vec):
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec

def get_vector(cv2_img, model, device):
    """CV2 image → ResNet18 → normalized 512-dim vector"""
    # CV2 (BGR) → PIL (RGB)
    pil_img = Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))
    tensor  = preprocess_transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        vec = model(tensor).cpu().numpy()[0]

    return l2_normalize(vec)


# ══════════════════════════════════════════════════════════════════════
# MAIN — Build Database
# ══════════════════════════════════════════════════════════════════════
def main():
    print("🚀 LEGEND DATABASE REBUILDER")
    print("="*60)
    print("Applying SAME preprocessing as drawings to legend crops...")
    print()

    # Load ResNet18
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Device: {device}")

    model = models.resnet18(pretrained=True)
    model.fc = nn.Identity()   # Remove classification head → 512-dim output
    model    = model.to(device)
    model.eval()

    if not os.path.isdir(LEGEND_CROPS_FOLDER):
        print(f"❌ Folder not found: {LEGEND_CROPS_FOLDER}")
        return

    image_files = [f for f in os.listdir(LEGEND_CROPS_FOLDER)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print(f"📁 Found {len(image_files)} legend symbols\n")

    database    = {}
    failed      = []

    for idx, fname in enumerate(image_files):
        label    = os.path.splitext(fname)[0]
        img_path = os.path.join(LEGEND_CROPS_FOLDER, fname)

        # ── Step 1: Same preprocessing as drawings ───────────────────
        preprocessed = enhanced_preprocess(img_path)
        if preprocessed is None:
            failed.append(fname)
            continue

        # ── Step 2: Augmentations ────────────────────────────────────
        augmented = get_augmentations(preprocessed)

        # ── Step 3: Vector for each augmentation ─────────────────────
        all_vectors = []
        for aug_img in augmented:
            try:
                vec = get_vector(aug_img, model, device)
                all_vectors.append(vec)
            except Exception as e:
                print(f"  ⚠️  Aug error for {label}: {e}")

        if not all_vectors:
            failed.append(fname)
            continue

        # ── Step 4: Average vector (robust representation) ───────────
        avg_vec = np.mean(all_vectors, axis=0)
        avg_vec = l2_normalize(avg_vec)

        database[label] = avg_vec

        print(f"  [{idx+1:2d}/{len(image_files)}] ✅ {label[:50]}"
              f"  ({len(augmented)} augs, norm={np.linalg.norm(avg_vec):.4f})")

    # Save
    with open(OUTPUT_PKL, 'wb') as f:
        pickle.dump(database, f)

    # Report
    print(f"\n{'='*60}")
    print(f"📊 DONE")
    print(f"{'='*60}")
    print(f"  ✅ Symbols processed : {len(database)}")
    print(f"  ❌ Failed            : {len(failed)}")
    if failed:
        print(f"  Failed files: {failed}")
    print(f"\n  📁 Saved: {OUTPUT_PKL}")
    print(f"\n  ⚠️  Ab pipeline mein PKL_FILE change karo:")
    print(f'     PKL_FILE = "{OUTPUT_PKL}"')
    print(f"\n✅ Database rebuild complete!")


if __name__ == "__main__":
    main()