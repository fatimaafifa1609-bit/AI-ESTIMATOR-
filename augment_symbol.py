import os
import cv2
import numpy as np
import glob
import shutil

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════
INPUT_FOLDER = 'sliced_symbols_db'       # Yahan aapki original cropped symbols hain
OUTPUT_FOLDER = 'augmented_db'  # Yahan naye augmented images save hongi
TARGET_SIZE = 64                # Final image ka size (optional, resize karega)

# Agar output folder pehle se hai to usse clean karein
if os.path.exists(OUTPUT_FOLDER):
    shutil.rmtree(OUTPUT_FOLDER)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print(f"🚀 Starting Augmentation...")
print(f"   Input  : {INPUT_FOLDER}")
print(f"   Output : {OUTPUT_FOLDER}")

# ══════════════════════════════════════════════════════════
#  FUNCTION: PREPARE IMAGE (Binarize + Resize)
# ══════════════════════════════════════════════════════════
def prepare_image(img_path, target_size):
    """Image ko load karke clean binary (Black/White) banaata hai."""
    # Read as Grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None

    # Resize
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # Binarize (Otsu's thresholding) - Lines ko pure black aur bg white
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Ensure White Background (Blueprint standard)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
        
    return binary

# ══════════════════════════════════════════════════════════
#  AUGMENTATION FUNCTIONS
# ══════════════════════════════════════════════════════════
def apply_rotations(img, base_name):
    variations = []
    # 90, 180, 270 degree rotations
    for angle in [90, 180, 270]:
        M = cv2.getRotationMatrix2D((TARGET_SIZE//2, TARGET_SIZE//2), angle, 1.0)
        rot = cv2.warpAffine(img, M, (TARGET_SIZE, TARGET_SIZE),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        variations.append((f"{base_name}_rot{angle}.jpg", rot))
    return variations

def apply_thickness(img, base_name):
    variations = []
    # Circular kernel for natural thickening
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    
    # Thick (Dilate 1 time)
    thick = cv2.dilate(img, kernel, iterations=1)
    variations.append((f"{base_name}_thick.jpg", thick))
    
    # Thicker (Dilate 2 times)
    thicker = cv2.dilate(img, kernel, iterations=2)
    variations.append((f"{base_name}_thicker.jpg", thicker))
    
    return variations

def apply_shifts(img, base_name):
    variations = []
    # Shift amount (pixels)
    shift = 4 
    
    # Right, Left, Down, Up
    shifts = [
        (shift, 0, 'right'),
        (-shift, 0, 'left'),
        (0, shift, 'down'),
        (0, -shift, 'up')
    ]
    
    for dx, dy, direction in shifts:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(img, M, (TARGET_SIZE, TARGET_SIZE),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        variations.append((f"{base_name}_shift_{direction}.jpg", shifted))
        
    return variations

# ══════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════

# Sabhi images fetch karein
image_files = glob.glob(os.path.join(INPUT_FOLDER, '*.*'))
count = 0

for img_path in sorted(image_files):
    # Get base name (e.g., "resistor")
    filename = os.path.basename(img_path)
    class_name = os.path.splitext(filename)[0]
    safe_name = "".join(c if c.isalnum() else "_" for c in class_name)

    # Image prepare karein (Clean B/W)
    clean_img = prepare_image(img_path, TARGET_SIZE)
    if clean_img is None:
        continue

    # 1. Save Original
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{safe_name}_original.jpg"), clean_img)
    count += 1

    # 2. Generate & Save Rotations
    for name, aug_img in apply_rotations(clean_img, safe_name):
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, name), aug_img)
        count += 1

    # 3. Generate & Save Thickness
    for name, aug_img in apply_thickness(clean_img, safe_name):
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, name), aug_img)
        count += 1

    # 4. Generate & Save Shifts
    for name, aug_img in apply_shifts(clean_img, safe_name):
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, name), aug_img)
        count += 1

    print(f"   ✅ Processed: {class_name}")

print(f"\n{'='*50}")
print(f"🎉 Done! Total images created: {count}")
print(f"📁 Check folder: {OUTPUT_FOLDER}/")