import cv2
import os
import torch
import numpy as np
from spandrel import ModelLoader

# ══════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════
INPUT_FOLDER   = r'C:\Users\Yolo1\PDF-Extract-Kit\sliced_symbols_db'
OUTPUT_FOLDER  = r'C:\Users\Yolo1\PDF-Extract-Kit\Reference_Augmented_Complete'

# SwinIR Model Path
MODEL_PATH     = "swir.pth" 

# Thickness Kernel Size (2 ya 3 rakhein, 3 zyada thick/thin karega)
KERNEL_SIZE = 2 
# ══════════════════════════════════════════════════════════

def apply_morphology(img, operation):
    """
    Thin aur Thick banane ke liye morphology use karti hai.
    Assumes: Black lines (0) on White background (255).
    """
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    
    if operation == 'thin':
        # Dilate white pixels -> Black lines patli hongi
        return cv2.dilate(img, kernel, iterations=1)
    
    elif operation == 'thick':
        # Erode white pixels -> Black lines moti hongi
        return cv2.erode(img, kernel, iterations=1)
        
    return img

def process_references():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # 1. Device & Model Load
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Using device: {device}")

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found!")
        return

    print("⏳ Loading SwinIR Model...")
    try:
        model = ModelLoader().load_from_file(MODEL_PATH)
        model.to(device)
        model.eval()
        print("✅ Model Loaded!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"🔍 Processing {len(files)} Symbols with Thickness & Rotation...\n")

    for img_name in files:
        path = os.path.join(INPUT_FOLDER, img_name)
        img = cv2.imread(path)
        if img is None: continue

        # --- STEP 1: SwinIR Enhancement ---
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                output_tensor = model(img_tensor)

            output_tensor = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            output_img = np.clip(output_tensor * 255, 0, 255).astype(np.uint8)
            output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
            
            # Resize to 128x128
            base_img = cv2.resize(output_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        except:
            base_img = cv2.resize(img, (64, 64))

        # --- STEP 2: Pre-processing for Morphology ---
        # Morphology ke liye image ko Binary (Black & White) karna behtar hota hai
        gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
        
        # Thresholding: White background (255), Black Symbol (0)
        # Agar symbol white hai aur background black, to cv2.THRESH_BINARY_INV use karein
        # Yahan hum assume kar rahe hain ke background white hai (standard drawings)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Check: Agar majority white hai, to theek hai. Agar black hai to invert karein
        # (Taake background hamesha white ho)
        if np.mean(binary) < 127: # Agar image ka average dark hai
            binary = 255 - binary

        # --- STEP 3: Thickness Variations ---
        variations = {
            "thin":   apply_morphology(binary, 'thin'),
            "normal": binary, 
            "thick":  apply_morphology(binary, 'thick')
        }

        # --- STEP 4: Rotation & Save ---
        base_name = os.path.splitext(img_name)[0]
        
        for var_name, var_img in variations.items():
            # Har variation ke 4 rotations
            rotations = {
                "0":   var_img,
                "90":  cv2.rotate(var_img, cv2.ROTATE_90_CLOCKWISE),
                "180": cv2.rotate(var_img, cv2.ROTATE_180),
                "270": cv2.rotate(var_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            }
            
            for angle, final_img in rotations.items():
                # Filename: Symbol_thick_rot90.png
                save_name = f"{base_name}_{var_name}_rot{angle}.png"
                save_path = os.path.join(OUTPUT_FOLDER, save_name)
                cv2.imwrite(save_path, final_img)

        print(f"   ✅ Done: {img_name} (Created 9 variations)")

    print(f"\n✅ COMPLETE!")
    print(f"📁 Total Images Created: {len(files) * 12} (3 Thickness x 4 Rotations)")
    print(f"📂 Saved in: '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    process_references()