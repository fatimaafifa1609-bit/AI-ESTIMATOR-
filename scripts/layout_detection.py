import os
import sys
import os.path as osp
import argparse

# Add parent directory to path to import local modules
sys.path.append(osp.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from pdf_extract_kit.utils.config_loader import load_config, initialize_tasks_and_models
import pdf_extract_kit.tasks

TASK_NAME = 'layout_detection'

def parse_args():
    parser = argparse.ArgumentParser(description="Run a task with a given configuration file.")
    parser.add_argument('--config', type=str, required=True, help='Path to the configuration file.')
    return parser.parse_args()

def main(config_path):
    # 1. Load Configuration and Initialize Models
    config = load_config(config_path)
    task_instances = initialize_tasks_and_models(config)

    # 2. Get Input and Output paths from config
    input_data = config.get('inputs', None)
    result_path = config.get('outputs', os.path.join('outputs', TASK_NAME))

    # Ensure the output directory exists
    os.makedirs(result_path, exist_ok=True)

    # 3. Initialize the specific task (Layout Detection)
    model_layout_detection = task_instances[TASK_NAME]

    print(f"🚀 Starting {TASK_NAME} on: {input_data}")
    
    # 4. Run Prediction (Note: This usually expects a folder of IMAGES, not a PDF)
    detection_results = model_layout_detection.predict_images(input_data, result_path)

    print("💾 Saving JSON files using built-in method...")
    
    if not detection_results:
        print("⚠️ No detection results found.")
        return

    for result in detection_results:
        # Check if the result object has the 'path' attribute
        if hasattr(result, 'path'):
            # 1. Extract the original image path
            img_path = result.path
            img_name = os.path.basename(img_path)
            
            # 2. Define the JSON filename (e.g., image1.jpg -> image1.json)
            json_name = os.path.splitext(img_name)[0] + ".json"
            json_save_path = os.path.join(result_path, json_name)
            
            # 3. Convert result to JSON string
            json_str = result.tojson()
            
            # 4. Save to file
            with open(json_save_path, 'w', encoding='utf-8') as f:
                f.write(json_str)
            
            print(f"✅ Saved: {json_name}")
        else:
            # Handle cases where result might be a dict or different format
            print(f"⚠️ Skipping a result item: missing 'path' attribute.")
            
    print(f'🏁 The predicted results can be found at: {result_path}')

if __name__ == "__main__":
    args = parse_args()
    main(args.config)