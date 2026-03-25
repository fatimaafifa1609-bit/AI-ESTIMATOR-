import cv2
import json
import os
import re
from pathlib import Path

# --- CONFIGURATION ---
CONFIDENCE_THRESHOLD = 0.50  

# --- SIZE FILTERS (LOGO REMOVAL) ---
# Agar logo extract ho raha hai, toh in values ko badhayein.
# Electrical diagrams bade hote hain, logos chote.
MIN_WIDTH = 400              # Kam se kam 400 pixel chahiye
MIN_HEIGHT = 400             # Kam se kam 400 pixel chahiye
MIN_AREA = 150000            # Total area (Width x Height) kam se kam 150,000 pixels hona chahiye
# -------------------------------

ALLOWED_CLASSES = ['figure', 'image', 'diagram', 'drawing'] 

def clean_plan_name(filename):
    name = re.sub(r'_page_\d+_layout', '', filename, flags=re.IGNORECASE)
    name = re.sub(r'_layout', '', name, flags=re.IGNORECASE)
    name = re.sub(r'_page_\d+', '', name, flags=re.IGNORECASE)
    name = Path(name).stem
    return name

def extract_filtered_diagrams(image_folder, json_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    image_extensions = ('.jpg', '.jpeg', '.png')
    images = [f for f in os.listdir(image_folder) if f.lower().endswith(image_extensions)]
    
    total_extracted = 0
    skipped_tables = 0
    skipped_logos = 0 # Counting small items as logos
    skipped_low_conf = 0
    
    print(f"🔍 Scanning: {image_folder}")
    print(f"🎯 Filtering for: {ALLOWED_CLASSES}")
    print(f"📏 Min Size: >{MIN_WIDTH}x{MIN_HEIGHT}px OR Area > {MIN_AREA}px")

    for idx, img_name in enumerate(images):
        print(f"[{idx+1}/{len(images)}] Processing: {img_name}...")
        
        img_path = os.path.join(image_folder, img_name)
        json_name = Path(img_name).stem + ".json"
        json_path = os.path.join(json_folder, json_name)
        
        if not os.path.exists(json_path):
            json_name = clean_plan_name(img_name) + ".json"
            json_path = os.path.join(json_folder, json_name)

        if not os.path.exists(json_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except:
            continue

        for detection in data:
            class_name = detection.get('name', '').lower()
            confidence = float(detection.get('confidence', 0.0))
            
            # 1. Filter Class
            if class_name not in ALLOWED_CLASSES:
                if 'table' in class_name:
                    skipped_tables += 1
                continue
            
            # 2. Filter Confidence
            if confidence < CONFIDENCE_THRESHOLD:
                skipped_low_conf += 1
                continue

            # 3. Calculate Box
            box = detection.get('box', {})
            try:
                x1 = int(box.get('x1', 0))
                y1 = int(box.get('y1', 0))
                x2 = int(box.get('x2', 0))
                y2 = int(box.get('y2', 0))
            except ValueError:
                continue
            
            if x2 <= x1 or y2 <= y1:
                continue

            crop_width = x2 - x1
            crop_height = y2 - y1
            crop_area = crop_width * crop_height

            # 4. FILTER BY SIZE (To remove Logos)
            # Agar image choti hai, ya area kam hai, toh wo logo maan kar skip karenge
            if crop_width < MIN_WIDTH or crop_height < MIN_HEIGHT or crop_area < MIN_AREA:
                skipped_logos += 1
                # Debug print (Optional, agar dekhna hai toh comment hata dein)
                # print(f"    🚫 Skipped small item (Logo?): {crop_width}x{crop_height}")
                continue

            # 5. Crop and Save
            crop_img = img[y1:y2, x1:x2]

            if crop_img.size == 0:
                continue

            plan_name = clean_plan_name(img_name)
            save_name = f"{plan_name}_diagram_{total_extracted + 1}.jpg"
            save_path = os.path.join(output_folder, save_name)
            
            cv2.imwrite(save_path, crop_img)
            print(f"  ✅ Saved: {save_name} (Size: {crop_width}x{crop_height})")
            total_extracted += 1
            
    print(f"\n{'='*60}")
    print(f"✨ Extraction Complete!")
    print(f"📊 Total Diagrams Extracted: {total_extracted}")
    print(f"🚫 Skipped (Tables): {skipped_tables}")
    print(f"🚫 Skipped (Logos/Small Items): {skipped_logos}")
    print(f"📉 Skipped (Low Confidence): {skipped_low_conf}")
    print(f"📁 Output Folder: {output_folder}")
    print(f"{'='*60}")

if __name__ == "__main__":
    INPUT_FOLDER = 'outputs/layout_detection' 
    JSON_FOLDER = 'outputs/layout_detection'    
    OUTPUT_FOLDER = 'final_clean_diagrams'      
    
    extract_filtered_diagrams(INPUT_FOLDER, JSON_FOLDER, OUTPUT_FOLDER)


