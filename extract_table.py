import cv2
import os
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════
# 1. Folder jahan PDF se convert ki hui POORI images hain
INPUT_FOLDER = r'C:\Users\Yolo1\PDF-Extract-Kit\assets\demo\converted_images'

# 2. Aap ka trained Legend Box detection model
LEGEND_MODEL_PATH = 'legend_model.pt'

# 3. Jahan cropped legend tables save honge
OUTPUT_FOLDER = 'extracted_legend_tables'
# ══════════════════════════════════════════════════════════

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("⏳ Loading Legend Detection Model...")
try:
    model = YOLO(LEGEND_MODEL_PATH)
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# Get images
images = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
print(f"🚀 Scanning {len(images)} images for Legend Boxes...")

count = 0

for img_name in images:
    img_path = os.path.join(INPUT_FOLDER, img_name)
    img = cv2.imread(img_path)
    
    if img is None: continue
    
    # Run Detection
    results = model(img, conf=0.30, verbose=False)
    
    if results and len(results[0].boxes) > 0:
        # Get all boxes
        boxes = results[0].boxes.xyxy.cpu().numpy()
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            
            # Crop the Legend Table
            legend_crop = img[y1:y2, x1:x2]
            
            # Save
            save_name = f"legend_{img_name}"
            save_path = os.path.join(OUTPUT_FOLDER, save_name)
            cv2.imwrite(save_path, legend_crop)
            
            print(f"   ✅ Saved: {save_name}")
            count += 1
    else:
        print(f"   ⚪ No legend found in: {img_name}")

print(f"\n✅ Done! Total {count} Legend Tables saved in '{OUTPUT_FOLDER}'")