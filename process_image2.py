import cv2
import numpy as np
import os
from pathlib import Path

def enhanced_preprocess(img_path, output_path):
    """
    Enhanced preprocessing specifically for circuit/engineering diagrams.
    (Aapka logic jo aapne provide kiya)
    """
    # 1. Load in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"❌ Could not read: {img_path}")
        return None
    
    try:
        # 2. Denoise first (helps with adaptive thresholding)
        # Note: Ye step thora slow ho sakta hai. Agar bahut time lage toh is line ko comment kar dein.
        denoised = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
        
        # 3. Adaptive thresholding with optimized parameters
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15,  # Larger block size for smoother results
            3    # Adjusted constant
        )
        
        # 4. Morphological operations to clean up
        # Connect broken lines (Switches ke gaps bharne ke liye zaroori)
        kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_line)
        
        # Remove small noise
        kernel_noise = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_noise)
        
        # 5. Optional: Sharpen edges
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        binary = cv2.filter2D(binary, -1, kernel_sharpen)
        
        # 6. Ensure it's pure black and white
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
        
        # 7. Convert to RGB for model
        rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        
        # Save
        cv2.imwrite(output_path, rgb)
        return rgb

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

# --- CONFIGURATION ---
INPUT_FOLDER = 'final_clean_diagrams'      # Aapki "Title-free" crops wahan hain
OUTPUT_FOLDER = 'preprocessed_enhanced'    # Enhanced images yahan save hongi
# ---------------------

if not os.path.exists(INPUT_FOLDER):
    print(f"❌ Folder not found: {INPUT_FOLDER}")
else:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    images = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"🚀 Starting Enhanced Preprocessing on {len(images)} images...")
    
    for i, img_name in enumerate(images):
        input_path = os.path.join(INPUT_FOLDER, img_name)
        output_path = os.path.join(OUTPUT_FOLDER, img_name)
        
        enhanced_preprocess(input_path, output_path)
        
        if (i + 1) % 10 == 0:
            print(f"Processed {i+1}/{len(images)} images...")

    print("✅ All images Enhanced!")
    print(f"📁 Saved in: {OUTPUT_FOLDER}")