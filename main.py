import os
import subprocess
import sys
from datetime import datetime

# ═══════════════════════════════════════════════════════════
# CONFIGURATION (Yahan apni settings set karein)
# ═══════════════════════════════════════════════════════════
INPUT_PDF_FOLDER = r"C:\Users\Yolo1\PDF-Extract-Kit\assets\demo\pdfs"       
OUTPUT_MAIN_FOLDER = "./pipeline_output" # Sab result yahan save hoga
DPI = 400

# Model Paths
YOLO_MODEL = r"C:\Users\Yolo1\PDF-Extract-Kit\best (1).pt"
#SAM_MODEL = "sam_vit_b_01ec64.pth"
DB_PATH = r"C:\Users\Yolo1\PDF-Extract-Kit\Reference_Augmented_Complete"

# ═══════════════════════════════════════════════════════════
# MAIN LOGIC
# ═══════════════════════════════════════════════════════════

def run_command(command, step_name):
    """Helper function to run commands and show progress"""
    print(f"\n{'='*60}")
    print(f"⏳ Step: {step_name}")
    print(f"{'='*60}")
    
    # Run the command
    result = subprocess.run(command, shell=True)
    
    if result.returncode != 0:
        print(f"❌ Error in {step_name}")
        return False
    
    print(f"✅ {step_name} Complete!")
    return True

def main():
    start_time = datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")
    
    # Create Output Folders
    run_folder = os.path.join(OUTPUT_MAIN_FOLDER, f"run_{timestamp}")
    images_folder = os.path.join(run_folder, "1_converted_images")
    json_folder = os.path.join(run_folder, "2_detection_json")
    result_folder = os.path.join(run_folder, "3_final_results")
    
    os.makedirs(images_folder, exist_ok=True)
    os.makedirs(json_folder, exist_ok=True)
    os.makedirs(result_folder, exist_ok=True)
    
    print(f"📁 Workspace created: {run_folder}")

    # Gather PDFs
    pdf_files = [f for f in os.listdir(INPUT_PDF_FOLDER) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDFs found in input folder!")
        return

    print(f"🔎 Found {len(pdf_files)} PDF files to process.")

    # --- LOOP THROUGH EACH PDF ---
    for pdf_file in pdf_files:
        pdf_path = os.path.join(INPUT_PDF_FOLDER, pdf_file)
        print(f"\n\n🚀 Processing: {pdf_file}")
        
        # --- STEP 1: CONVERT PDF TO IMAGE ---
        # Command: python convert.py --input "file.pdf" --output "folder"
        cmd1 = f'python convert_pdf.py --input "{pdf_path}" --output "{images_folder}" --dpi {DPI}'
        
        success1 = run_command(cmd1, "PDF to Image Conversion")
        if not success1: continue

        # --- STEP 2: YOLO DETECTION ---
        # Command: python manual_sahi_2.py --images "folder" --output "json"
        output_json = os.path.join(json_folder, f"{os.path.splitext(pdf_file)[0]}_detections.json")
        
        cmd2 = f'python manual_sahi_2.py --input "{images_folder}" --output "{output_json}"'
        
        success2 = run_command(cmd2, "YOLO Detection")
        if not success2: continue

        # --- STEP 3: VERIFICATION ---
        # Command: python verification.py --json "file.json" --images "folder" --output "results"
        cmd3 = f'python verification.py --json "{output_json}" --images "{images_folder}" --output "{result_folder}" --db "{DB_PATH}"'
        
        success3 = run_command(cmd3, "DINO Verification")
        if not success3: continue

    print("\n\n" + "="*60)
    print("✅ PIPELINE FINISHED!")
    print(f"📂 All results saved in: {run_folder}")
    print("="*60)

if __name__ == "__main__":
    main()