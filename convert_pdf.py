# import os
# from pdf2image import convert_from_path

# # --- SETTINGS ---
# pdf_path = r'C:\Users\afifa.fatima\PDF-Extract-Kit\assets\demo\PDFs\7 Brew Bloomingdale Electrical (2).pdf'
# output_folder = r'C:\Users\afifa.fatima\PDF-Extract-Kit\assets\demo\converted_images'
# poppler_bin = r'C:\Users\afifa.fatima\PDF-Extract-Kit\poppler\Library\bin'  # Poppler binaries ka path (Windows users ke liye zaroori)
# # Folder banayein agar nahi hai
# if not os.path.exists(output_folder):
#     os.makedirs(output_folder)

# print("Converting PDF to images... Please wait.")

# # PDF convert karein (Agar Poppler path error aaye toh poppler_path='C:/path/to/poppler/bin' add karein)
# images = convert_from_path(pdf_path)

# for i, image in enumerate(images):
#     image_name = f'page_{i+1}.png'
#     image.save(os.path.join(output_folder, image_name), 'PNG')
#     print(f"Saved: {image_name}")

# print(f"\nSuccess! All pages saved in: {output_folder}")





# import os
# import fitz  # PyMuPDF
# import argparse

# # Yeh lines script ke start mein daalein
# parser = argparse.ArgumentParser()
# parser.add_argument('--input', required=True, help='Path to PDF')
# parser.add_argument('--output', required=True, help='Output folder')
# parser.add_argument('--dpi', type=int, default=400)
# args = parser.parse_args()


# # --- SETTINGS ---
# pdf_path = r'c:\Users\Yolo1\PDF-Extract-Kit\assets\demo\PDFs\7 Brew Bloomingdale Electrical (2).pdf'
# output_folder = os.path.join(os.path.dirname(pdf_path), 'c:\\Users\\Yolo1\\PDF-Extract-Kit\\assets\\demo\\converted_images')
# DPI_SCALE = 400
# os.makedirs(output_folder, exist_ok=True)

# print("🔍 Processing PDF with Smart Rendering...")

# doc = fitz.open(pdf_path)

# for page_index in range(len(doc)):
#     page = doc.load_page(page_index)
#     drawings = page.get_drawings()
#     text_content = page.get_text()
    
#     # Check: Vector hai ya Scan?
#     is_vector = len(drawings) > 0 or len(text_content.strip()) > 0
    
#     image_name = f'page_{page_index + 1}.png'
#     save_path = os.path.join(output_folder, image_name)

#     if is_vector:
#         print(f"   ✅ Page {page_index + 1}: Vector PDF -> Rendering at SUPER HIGH RESOLUTION (4x Zoom)...")
        
#         # --- MAGIC STEP ---
#         # Vector ko 4x zoom karke render karein (4000px+ resolution)
#         # Yeh SAHI aur Upscaling dono se behtar result dega kyunke lines perfect hain
#         mat = fitz.Matrix(4, 4) 
#         pix = page.get_pixmap(matrix=mat)
        
#         pix.save(save_path)
#     else:
#         print(f"   📷 Page {page_index + 1}: Raster PDF -> Saving at Normal Resolution...")
        
#         # Scan PDF ko normal save karein (Baad mein code mein upscale hoga)
#         mat = fitz.Matrix(2, 2) # Thoda zoom toh hi kar dein
#         pix = page.get_pixmap(matrix=mat)
        
#         pix.save(save_path)

# doc.close()
# print("\n✅ Done! All pages saved as High-Res Images.")
# print("Ab is folder ko 'preprocessed_enhanced' mein copy karke detection code run karein.")
import os
import sys
import argparse
from pdf2image import convert_from_path
from PIL import Image
import numpy as np
import cv2

# --- UTF-8 ENCODING FIX FOR WINDOWS ---
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

def convert_pdf_to_images(pdf_path, output_dir, dpi=400):
    """
    Converts PDF to high-res images, handling errors.
    """
    # Create output folder if not exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Processing PDF: {os.path.basename(pdf_path)}")
    
    try:
        # Convert PDF to list of images
        images = convert_from_path(pdf_path, dpi=dpi)
        
        print(f"Found {len(images)} pages.")
        
        saved_paths = []
        
        for i, image in enumerate(images):
            # Save as PNG
            output_filename = f"{os.path.splitext(os.path.basename(pdf_path))[0]}_page_{i+1}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            image.save(output_path, 'PNG')
            saved_paths.append(output_path)
            
        print(f"Successfully converted {len(saved_paths)} pages.")
        return saved_paths

    except Exception as e:
        print(f"Error converting PDF: {e}")
        return []

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PDF to Images")
    parser.add_argument('--input', required=True, help='Path to input PDF file')
    parser.add_argument('--output', required=True, help='Output directory for images')
    parser.add_argument('--dpi', type=int, default=400, help='DPI for conversion')
    
    args = parser.parse_args()
    
    # Run Conversion
    convert_pdf_to_images(args.input, args.output, args.dpi)