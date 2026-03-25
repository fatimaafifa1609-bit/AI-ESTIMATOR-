import cv2
import os
import numpy as np
from tqdm import tqdm
import shutil
import random

# --- CONFIG ---
INPUT_FOLDER = 'sliced_symbols_db'   # Clean symbols
OUTPUT_FOLDER = 'augmented_symbols_db'  # New folder

# Clean Output
if os.path.exists(OUTPUT_FOLDER):
    shutil.rmtree(OUTPUT_FOLDER)
os.makedirs(OUTPUT_FOLDER)

def vary_thickness(img_bgr, intensity):
    """
    Intensity: 1 (Light), 2 (Medium), 3 (Heavy)
    """
    # 1. Convert to Binary
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Invert: Symbol White, Background Black (for dilation)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 2. Dilate (Thicken Lines)
    if intensity == 'light':
        kernel = np.ones((2, 2), np.uint8)
        iterations = 1
    elif intensity == 'medium':
        kernel = np.ones((3, 3), np.uint8)
        iterations = 1
    elif intensity == 'heavy':
        kernel = np.ones((3, 3), np.uint8)
        iterations = 2
        
    thick_binary = cv2.dilate(binary, kernel, iterations=iterations)
    
    # 3. Invert back (Symbol Black, Background White)
    final_binary = cv2.bitwise_not(thick_binary)
    
    # Convert back to BGR (3 channels)
    return cv2.cvtColor(final_binary, cv2.COLOR_GRAY2BGR)

def add_zoom_variation(img, zoom_factor):
    """Apply zoom variation to the image"""
    if zoom_factor == 1.0:
        return img
    
    height, width = img.shape[:2]
    new_size = (int(width * zoom_factor), int(height * zoom_factor))
    
    # Use cubic interpolation for better quality
    return cv2.resize(img, new_size, interpolation=cv2.INTER_CUBIC)

def add_noise(img, noise_level=0.01):
    """Add random noise to the image"""
    if noise_level == 0:
        return img
    
    noise = np.random.normal(0, noise_level * 255, img.shape).astype(np.uint8)
    return cv2.add(img, noise)

def rotate_image(img, angle):
    """Rotate image by given angle"""
    if angle == 0:
        return img
    
    height, width = img.shape[:2]
    center = (width // 2, height // 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Perform rotation
    return cv2.warpAffine(img, M, (width, height), 
                        flags=cv2.INTER_CUBIC, 
                        borderMode=cv2.BORDER_REPLICATE)

def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """Adjust brightness and contrast"""
    if brightness == 0 and contrast == 0:
        return img
    
    # Convert to float for calculations
    img_float = img.astype(np.float32)
    
    # Apply brightness and contrast
    img_float = img_float * (1 + contrast/100.0) + brightness
    
    # Clip values to valid range
    img_float = np.clip(img_float, 0, 255)
    
    return img_float.astype(np.uint8)

# -------------------------------------------------------------------
# MAIN LOOP
# -------------------------------------------------------------------
print("🛠️ Generating Comprehensive Symbol Variations...")

files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg'))]

for fname in tqdm(files):
    path = os.path.join(INPUT_FOLDER, fname)
    img = cv2.imread(path)
    if img is None: continue
    
    base_name = os.path.splitext(fname)[0]
    
    # 1. Save Original (v0)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v0_original.png"), img)
    
    # 2. Thickness Variations
    img_light = vary_thickness(img, 'light')
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v1_light.png"), img_light)
    
    img_med = vary_thickness(img, 'medium')
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v2_medium.png"), img_med)
    
    img_heavy = vary_thickness(img, 'heavy')
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v3_heavy.png"), img_heavy)
    
    # 3. Zoom Variations
    img_zoom_in = add_zoom_variation(img, 1.1)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v4_zoom_in.png"), img_zoom_in)
    
    img_zoom_out = add_zoom_variation(img, 0.9)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v5_zoom_out.png"), img_zoom_out)
    
    # 4. Noise Variations
    img_light_noise = add_noise(img, 0.005)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v6_light_noise.png"), img_light_noise)
    
    img_med_noise = add_noise(img, 0.015)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v7_med_noise.png"), img_med_noise)
    
    # 5. Rotation Variations
    img_rot_5 = rotate_image(img, 5)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v8_rot_5.png"), img_rot_5)
    
    img_rot_neg5 = rotate_image(img, -5)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v9_rot_neg5.png"), img_rot_neg5)
    
    # 6. Combined Variations (Thickness + Zoom + Noise)
    img_combined = vary_thickness(img, 'medium')
    img_combined = add_zoom_variation(img_combined, 1.05)
    img_combined = add_noise(img_combined, 0.01)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v10_combined.png"), img_combined)
    
    # 7. Brightness/Contrast Variations
    img_bright = adjust_brightness_contrast(img, brightness=30)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v11_bright.png"), img_bright)
    
    img_contrast = adjust_brightness_contrast(img, contrast=20)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_v12_contrast.png"), img_contrast)

print(f"\n✅ Done! Augmented database saved in: '{OUTPUT_FOLDER}'")
print(f"📊 Total variations per symbol: 13 (including original)")