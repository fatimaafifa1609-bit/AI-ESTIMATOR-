import json
import cv2
import os

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════
# Yeh paths apne hisaab se set karein
JSON_FILE      = 'raw_detections.json'           # YOLO wali JSON file
IMAGES_FOLDER  = r'C:\Users\Yolo1\PDF-Extract-Kit\assets\demo\converted_images' # Original images wala folder
OUTPUT_FOLDER  = 'Cropped_Tags'                  # Jahan crop images save hongi

# Agar aap specific classes hi crop karna chahtein hain to is list mein likhein
# Khali list [] matlab SAB classes crop hongi
CLASSES_TO_CROP = [] 
# Example: CLASSES_TO_CROP = ['Emergency Lighting Fixtures', 'Fire Alarm']
# ══════════════════════════════════════════════════════════

def crop_tags():
    # 1. Output Folder bana lein
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"✅ Created output folder: {OUTPUT_FOLDER}")

    # 2. JSON File load karein
    if not os.path.exists(JSON_FILE):
        print(f"❌ Error: JSON file not found at {JSON_FILE}")
        return

    with open(JSON_FILE, 'r') as f:
        data = json.load(f)

    print(f"📂 Found data for {len(data)} images in JSON.")

    total_crops = 0

    # 3. Har image ke data par loop karein
    for img_data in data:
        img_name = img_data.get('image_name')
        target_w = img_data.get('image_width')
        target_h = img_data.get('image_height')
        detections = img_data.get('detections', [])

        # Image ka full path bana lein
        img_path = os.path.join(IMAGES_FOLDER, img_name)

        if not os.path.exists(img_path):
            print(f"   ⚠️ Image not found: {img_name} - Skipping")
            continue

        # 4. Image load karein
        original_img = cv2.imread(img_path)
        if original_img is None:
            print(f"   ⚠️ Could not read image: {img_name}")
            continue

        # 5. RESIZE STEP (Sab se zaroori step)
        # JSON wali image size match karna zaroori hai coordinates ke liye
        # Aapki script resize karti thi detection se pehle, to hum bhi yahan karein ge
        resized_img = cv2.resize(original_img, (target_w, target_h), interpolation=cv2.INTER_AREA)

        print(f"🔍 Processing: {img_name} ({len(detections)} detections)")

        # 6. Detections par loop karein aur crop karein
        for idx, det in enumerate(detections):
            class_name = det['class']
            
            # Agar filter lagaya hai to check karein
            if len(CLASSES_TO_CROP) > 0 and class_name not in CLASSES_TO_CROP:
                continue

            # Coordinates nikalein (YOLO format: x_center, y_center, width, height)
            cx, cy = det['x'], det['y']
            w, h   = det['w'], det['h']

            # Center coordinates ko top-left (x1, y1) aur bottom-right (x2, y2) mein convert karein
            x1 = int(cx - w / 2)
            y1 = int(cy - h / 2)
            x2 = int(cx + w / 2)
            y2 = int(cy + h / 2)

            # Image boundaries check karein (taake error na aaye)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(target_w, x2)
            y2 = min(target_h, y2)

            # Crop karein
            cropped_tag = resized_img[y1:y2, x1:x2]

            # File name banayein (Class name + Image name + Index)
            # File name mein slashes ya special characters hatane ke liye
            safe_class_name = class_name.replace(" ", "_").replace("/", "-")
            save_name = f"{safe_class_name}_{os.path.splitext(img_name)[0]}_{idx}.png"
            save_path = os.path.join(OUTPUT_FOLDER, save_name)

            # Save karein
            cv2.imwrite(save_path, cropped_tag)
            total_crops += 1

    print("\n" + "═" * 50)
    print(f"✅ Process Complete!")
    print(f"📊 Total Crops Saved: {total_crops}")
    print(f"📁 Folder Location: {OUTPUT_FOLDER}")
    print("═" * 50)

if __name__ == "__main__":
    crop_tags()