import cv2
import os
import csv
import json
import numpy as np

# ✅ Use Ultralytics for local YOLO models (best.pt)
from ultralytics import YOLO
import argparse

# Yeh lines script ke start mein daalein
parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True, help='Path to PDF')
parser.add_argument('--output', required=True, help='Output folder')
parser.add_argument('--dpi', type=int, default=400)
args = parser.parse_args()


# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════
IMAGE_FOLDER  = '\assets\demo\converted_images'
OUTPUT_FOLDER = 'sahi_nms_clean_results'
SUMMARY_CSV   = 'quantity_takeoff_summary.csv'
OUTPUT_JSON   = 'raw_detections.json'
TILES_DIR     = 'extracted_tiles'

# ✅ LOCAL MODEL CONFIG
# Ensure 'best.pt' is in the same folder
MODEL_PATH = r"C:\Users\Yolo1\PDF-Extract-Kit\best (1).pt"  

# --- TILING ---
TILE_SIZE = 640
OVERLAP   = 0.3

# --- SMART RESIZE ---
MAX_DIMENSION = 4600
MIN_SCALE     = 2.0

# --- NMS THRESHOLDS ---
CONF_THRESHOLD = 0.05
NMS_THRESHOLD  = 0.20
# ══════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────
#  SETUP
# ──────────────────────────────────────────────────────────
for folder in [OUTPUT_FOLDER, TILES_DIR]:
    os.makedirs(folder, exist_ok=True)
    print(f"✅ Ready: {folder}")

# ✅ LOAD MODEL
print(f"⏳ Loading model from: {MODEL_PATH} ...")
try:
    model = YOLO(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Ensure 'best.pt' is in the same folder and 'ultralytics' is installed.")
    exit()

# ──────────────────────────────────────────────────────────
#  LOCAL INFERENCE FUNCTION
# ──────────────────────────────────────────────────────────
def infer_tile(tile_bgr):
    """
    Runs inference on a tile using Ultralytics YOLO.
    """
    # Run prediction
    # verbose=False keeps the console clean
    results = model(tile_bgr, conf=CONF_THRESHOLD, verbose=False)
    
    predictions = []
    
    if results and len(results) > 0:
        result = results[0]
        
        # Check if any boxes were found
        if result.boxes is not None and len(result.boxes) > 0:
            # Get box data (xywh = center_x, center_y, width, height)
            boxes = result.boxes.xywh.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            for i in range(len(boxes)):
                x, y, w, h = boxes[i]
                cls_id = class_ids[i]
                cls_name = result.names[cls_id]
                
                predictions.append({
                    'x': int(x),
                    'y': int(y),
                    'w': int(w),
                    'h': int(h),
                    'class': cls_name,
                    'conf': float(confs[i])
                })
            
    return predictions

# ──────────────────────────────────────────────────────────
#  SMART RESIZE
# ──────────────────────────────────────────────────────────
def smart_resize(img):
    h, w = img.shape[:2]
    scale = MAX_DIMENSION / max(w, h)
    if w < MAX_DIMENSION and h < MAX_DIMENSION:
        scale = max(scale, MIN_SCALE)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, scale

# ──────────────────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────────────────
global_csv_data  = []
all_json_results = []

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
]
print(f"\n🚀 Starting — {len(image_files)} images found.\n")

for img_idx, img_name in enumerate(image_files, 1):
    print(f"[{img_idx}/{len(image_files)}] {img_name}")
    img_path = os.path.join(IMAGE_FOLDER, img_name)

    original_img = cv2.imread(img_path)
    if original_img is None:
        print(f"   ❌ Could not load — skipping.\n")
        continue

    # ⚠️ PREPROCESSING:
    # Use original color image. If you trained on B&W, uncomment the next 3 lines.
    # gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    # _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # preprocessed = cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR)
    
    # Default: Use color
    preprocessed = original_img 

    # Smart resize
    working_img, scale = smart_resize(preprocessed)
    img_h, img_w = working_img.shape[:2]
    print(f"   📐 Resized to {img_w}x{img_h} (scale: {scale:.2f}x)")

    # Tiling setup
    stride = int(TILE_SIZE * (1 - OVERLAP))
    all_detections = []
    tile_count = 0
    failed_tiles = 0

    # Tiling loop
    for y in range(0, img_h, stride):
        for x in range(0, img_w, stride):
            x1, y1 = x, y
            x2 = min(x + TILE_SIZE, img_w)
            y2 = min(y + TILE_SIZE, img_h)

            tile = working_img[y1:y2, x1:x2]

            # Pad if necessary
            pad_h = TILE_SIZE - tile.shape[0]
            pad_w = TILE_SIZE - tile.shape[1]
            if pad_h > 0 or pad_w > 0:
                tile = cv2.copyMakeBorder(
                    tile, 0, pad_h, 0, pad_w,
                    cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )

            # Save tile for debugging (optional, can comment out to save disk space)
            # tile_path = os.path.join(TILES_DIR, f"{img_name}_y{y}_x{x}.jpg")
            # cv2.imwrite(tile_path, tile)

            # Call Local Inference
            predictions = infer_tile(tile)
            tile_count += 1

            if not predictions:
                failed_tiles += 1

            for pred in predictions:
                all_detections.append({
                    'x':    int(pred['x'] + x1), # Add tile offset
                    'y':    int(pred['y'] + y1), # Add tile offset
                    'w':    int(pred['w']),
                    'h':    int(pred['h']),
                    'class': pred['class'],
                    'conf':  pred['conf']
                })

    print(f"   📦 {tile_count} tiles | {len(all_detections)} raw detections "
          f"({failed_tiles} tiles empty)")

    # NMS per class
    final_detections = []
    if all_detections:
        for cls in set(d['class'] for d in all_detections):
            cls_dets = [d for d in all_detections if d['class'] == cls]
            boxes = [[d['x'], d['y'], d['w'], d['h']] for d in cls_dets]
            confs = [d['conf'] for d in cls_dets]
            indices = cv2.dnn.NMSBoxes(
                boxes, confs,
                score_threshold=CONF_THRESHOLD,
                nms_threshold=NMS_THRESHOLD
            )
            if len(indices) > 0:
                for i in indices.flatten():
                    final_detections.append(cls_dets[i])

    # Draw bounding boxes
    class_counts = {}
    for det in final_detections:
        cx, cy, bw, bh = det['x'], det['y'], det['w'], det['h']
        cls = det['class']
        bx1 = max(0, int(cx - bw / 2))
        by1 = max(0, int(cy - bh / 2))
        bx2 = min(img_w, int(cx + bw / 2))
        by2 = min(img_h, int(cy + bh / 2))
        
        color = (0, 255, 0) # Green
        cv2.rectangle(working_img, (bx1, by1), (bx2, by2), color, 2)
        cv2.putText(working_img, cls, (bx1, by1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        class_counts[cls] = class_counts.get(cls, 0) + 1

    # Save annotated image
    if class_counts:
        out_path = os.path.join(OUTPUT_FOLDER, f"clean_{img_name}")
        cv2.imwrite(out_path, working_img)
        for symbol, count in class_counts.items():
            global_csv_data.append({
                'Image Name':  img_name,
                'Symbol Type': symbol,
                'Quantity':    count
            })
        print(f"   ✅ {class_counts}\n")
    else:
        print(f"   ⚪ No detections after NMS.\n")

    # Accumulate JSON data
    all_json_results.append({
        "image_name":   img_name,
        "image_width":  img_w,
        "image_height": img_h,
        "scale_used":   round(scale, 3),
        "detections":   final_detections
    })

# ══════════════════════════════════════════════════════════
#  SAVE OUTPUTS
# ══════════════════════════════════════════════════════════
with open(SUMMARY_CSV, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['Image Name', 'Symbol Type', 'Quantity'])
    writer.writeheader()
    writer.writerows(global_csv_data)

with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(all_json_results, f, indent=4)

print("═" * 50)
print("✅ Process complete!")
print(f"📁 Annotated images : {OUTPUT_FOLDER}/")
print(f"📊 Summary CSV      : {SUMMARY_CSV}")
print(f"🗂️  Raw JSON          : {OUTPUT_JSON}")
print("═" * 50)