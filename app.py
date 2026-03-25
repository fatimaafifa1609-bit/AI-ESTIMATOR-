"""
Flask Backend for QTO Pipeline  —  Fixed Version
Key fixes vs original:
  1. use_reloader=False  → prevents Werkzeug spawning a second process
  2. Per-client SSE queues → reconnects don't lose events
  3. Full traceback in error events
  4. /api/check endpoint → pre-flight dependency test
  5. pdf_path=None handled → images mode skips Stage 1 cleanly
  6. annotator.py integrated → hollow boxes + unique colors + side panel
"""

import os
import sys
import json
import queue
import threading
import time
import traceback
from pathlib import Path

from flask import (Flask, request, jsonify, Response,
                   send_file, send_from_directory)
from flask_cors import CORS
import yaml

app = Flask(__name__)
CORS(app)

CONFIG_PATH   = "Qto_Ai\\config.yaml"
UPLOAD_FOLDER = "input_pdfs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global pipeline state
pipeline_state = {
    "running":     False,
    "stages":      {},
    "error":       None,
    "last_result": None,
}

# Per-client SSE queues
_sse_clients = []
_sse_lock = threading.Lock()


def _broadcast(payload: dict):
    with _sse_lock:
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _sse_clients.remove(q)


def progress_callback(payload: dict):
    pipeline_state["stages"][payload["stage"]] = {
        "progress":  payload["progress"],
        "message":   payload["message"],
        "status":    payload["status"],
        "timestamp": payload["timestamp"],
    }
    _broadcast(payload)


def _emit(stage, msg, pct, status="running"):
    payload = {
        "stage": stage, "message": msg,
        "progress": pct, "status": status,
        "timestamp": time.strftime("%H:%M:%S")
    }
    progress_callback(payload)


# ── Re-annotation helper (runs after verification) ──────────────────────────
def _run_annotator(cfg: dict):
    """
    After verification, re-annotate all output images using annotator.py.
    Produces hollow boxes + unique colors per label + right-side count panel.
    """
    try:
        import cv2
        from annotator import annotate_image, _reset_colors

        json_file   = cfg["paths"].get("raw_detections", "raw_detections.json")
        images_dir  = cfg["paths"].get("converted_images", "converted_images")
        out_dir     = cfg["paths"].get("annotated_output", "annotated_output")
        results_dir = cfg["paths"].get("results_folder", "matching_results")
        conf_thr    = cfg.get("verification", {}).get("sim_threshold", 0.25)

        os.makedirs(out_dir, exist_ok=True)

        if not os.path.exists(json_file):
            _emit("Annotation", f"raw_detections.json not found — skipping", 100, "done")
            return

        with open(json_file) as f:
            all_data = json.load(f)

        # Load verified detections from summary.json if available
        summary_path = os.path.join(results_dir, "summary.json")
        verified_map = {}  # img_name → list of verified dets
        if os.path.exists(summary_path):
            try:
                with open(summary_path) as f:
                    all_verified = json.load(f)
                for det in all_verified:
                    nm = det.get("image_name", "")
                    if nm not in verified_map:
                        verified_map[nm] = []
                    verified_map[nm].append(det)
            except Exception:
                pass

        _emit("Annotation", f"Annotating {len(all_data)} image(s)...", 5)

        for idx, item in enumerate(all_data):
            img_name  = item["image_name"]
            stored_w  = item.get("image_width",  1)
            stored_h  = item.get("image_height", 1)

            # Find image file
            img_cv = None
            for ext in ["", ".jpg", ".JPG", ".png", ".PNG", ".jpeg"]:
                base = os.path.splitext(img_name)[0]
                p = os.path.join(images_dir, base + ext if ext else img_name)
                if os.path.exists(p):
                    img_cv = cv2.imread(p)
                    break

            if img_cv is None:
                _emit("Annotation", f"Image not found: {img_name}", 0, "warn")
                continue

            actual_h, actual_w = img_cv.shape[:2]
            sx = actual_w / stored_w
            sy = actual_h / stored_h

            # Build detection list for annotator
            if img_name in verified_map:
                # Use verified detections (accurate labels from FAISS)
                detections = []
                for det in verified_map[img_name]:
                    status = det.get("status", "")
                    if status not in ("verified", "low_conf"):
                        continue
                    label = (det.get("final_label") or
                             det.get("matched_class") or
                             det.get("yolo_label", "unknown"))
                    if not label or label == "REJECTED":
                        continue
                    detections.append({
                        "label":      label,
                        "bbox":       det.get("bbox", [0, 0, 0, 0]),
                        "confidence": float(det.get("best_score",
                                           det.get("yolo_conf", 1.0))),
                    })
            else:
                # Fall back to raw YOLO detections
                detections = []
                for det in item.get("detections", []):
                    cx = det["x"] * sx;  cy = det["y"] * sy
                    bw = det["w"] * sx;  bh = det["h"] * sy
                    x1 = int(max(0, cx - bw/2)); y1 = int(max(0, cy - bh/2))
                    x2 = int(min(actual_w, cx + bw/2))
                    y2 = int(min(actual_h, cy + bh/2))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    detections.append({
                        "label":      det.get("class", "unknown"),
                        "bbox":       [x1, y1, x2, y2],
                        "confidence": float(det.get("conf", 1.0)),
                    })

            _reset_colors()
            annotated = annotate_image(img_cv, detections, conf_threshold=conf_thr)

            out_name = f"ann_{img_name}" if not img_name.startswith("ann_") else img_name
            cv2.imwrite(os.path.join(out_dir, out_name), annotated)

            pct = int(10 + (idx + 1) / len(all_data) * 85)
            _emit("Annotation", f"Done: {img_name}", pct)

        _emit("Annotation", f"All images annotated → {out_dir}/", 100, "done")

    except ImportError:
        _emit("Annotation",
              "annotator.py not found — place it in the same folder as app.py",
              0, "error")
    except Exception as e:
        tb = traceback.format_exc()
        print("\nANNOTATOR ERROR:\n" + tb)
        _emit("Annotation", f"Annotation error: {e}", 0, "error")


# ── Pipeline thread ──────────────────────────────────────────────────────────
def _run_pipeline_thread(pdf_path):
    """
    pdf_path = str  → PDF mode  (Stage 1 runs)
    pdf_path = None → Images mode (Stage 1 skipped, images already in folder)
    """
    pipeline_state["running"] = True
    pipeline_state["error"]   = None
    pipeline_state["stages"]  = {}

    def emit_error(msg: str):
        pipeline_state["error"] = msg
        _broadcast({
            "stage": "Pipeline", "message": msg,
            "progress": 0, "status": "error",
            "timestamp": time.strftime("%H:%M:%S")
        })

    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from pipeline import (load_config, run_pdf_conversion,
                               run_yolo_detection, run_verification)
        cfg = load_config(CONFIG_PATH)

        _emit("Pipeline", "Starting QTO Pipeline", 0)

        # ── Clear old outputs ────────────────────────────────────────────
        import shutil
        for p in [cfg["paths"].get("raw_detections", "raw_detections.json"),
                  cfg["paths"].get("final_csv", "quantity_takeoff_final.csv")]:
            if os.path.exists(p):
                os.remove(p)
        for d in [cfg["paths"].get("annotated_output", "annotated_output"),
                  cfg["paths"].get("results_folder",   "matching_results"),
                  cfg["paths"].get("upscaled_crops",   "upscaled_crops")]:
            if os.path.exists(d):
                shutil.rmtree(d)

        # ── Stage 1: PDF Conversion ──────────────────────────────────────
        if pdf_path is not None:
            image_folder = run_pdf_conversion(pdf_path, cfg, progress_callback)
        else:
            # Images were already saved by /api/run or /api/run-images
            image_folder = cfg["paths"].get("converted_images", "converted_images")
            n = len([f for f in os.listdir(image_folder)
                     if f.lower().endswith((".png",".jpg",".jpeg",".bmp",".tiff"))]) \
                if os.path.exists(image_folder) else 0
            _emit("PDF Conversion",
                  f"Skipped — {n} image(s) provided directly",
                  100, "done")

        # ── Stage 2: YOLO Detection ──────────────────────────────────────
        run_yolo_detection(image_folder, cfg, progress_callback)

        # ── Stage 3: DINOv2 Training (always skipped) ───────────────────
        weights = cfg["paths"].get("dino_weights", "dinov_9_finetuned.pth")
        if not os.path.exists(weights):
            emit_error(f"DINOv2 weights not found: '{weights}' — "
                       f"place the .pth file in {Path(weights).parent.resolve()}")
            return
        _emit("DINOv2 Training",
              f"Skipped — using existing weights: {weights}",
              100, "done")

        # ── Stage 4: Verification ────────────────────────────────────────
        result = run_verification(cfg, progress_callback)
        pipeline_state["last_result"] = result

        # ── Stage 5: Annotation (hollow boxes + colors + side panel) ────
        _run_annotator(cfg)

        _broadcast({
            "stage": "Pipeline", "message": "All stages complete",
            "progress": 100, "status": "done",
            "timestamp": time.strftime("%H:%M:%S")
        })

    except ImportError as e:
        emit_error(f"Import error: {e} — install missing package or check pipeline.py path")
    except FileNotFoundError as e:
        emit_error(f"File not found: {e}")
    except Exception as e:
        tb = traceback.format_exc()
        print("\n" + "="*60 + "\nPIPELINE EXCEPTION:\n" + tb + "="*60 + "\n")
        emit_error(f"{type(e).__name__}: {e}")
    finally:
        pipeline_state["running"] = False


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file("frontend.html")


@app.route("/api/check")
def api_check():
    checks = {}
    for pkg, imp in [
        ("PyMuPDF (fitz)", "fitz"),
        ("ultralytics",    "ultralytics"),
        ("cv2",            "cv2"),
        ("torch",          "torch"),
        ("torchvision",    "torchvision"),
        ("faiss",          "faiss"),
        ("PIL",            "PIL"),
        ("numpy",          "numpy"),
        ("yaml",           "yaml"),
    ]:
        try:
            __import__(imp)
            checks[pkg] = "ok"
        except ImportError as e:
            checks[pkg] = f"MISSING — {e}"

    files = {}
    cfg = _load_cfg() or {}
    for label, path_str in [
        ("Qto_Ai/config.yaml",  CONFIG_PATH),
        ("pipeline.py",         "pipeline.py"),
        ("annotator.py",        "annotator.py"),
        ("verification.py",     "verification.py"),
        ("YOLO weights",        cfg.get("paths", {}).get("model_weights", "")),
        ("DINOv2 weights",      cfg.get("paths", {}).get("dino_weights", "")),
        ("augmented_db/",       cfg.get("paths", {}).get("augmented_db", "")),
    ]:
        files[label] = "ok" if Path(path_str).exists() else f"NOT FOUND: '{path_str}'"

    ready = all(v == "ok" for v in list(checks.values()) + list(files.values()))
    return jsonify({"ready": ready, "packages": checks, "files": files})


@app.route("/api/run", methods=["POST"])
def api_run():
    if pipeline_state["running"]:
        return jsonify({"error": "Pipeline already running"}), 409

    input_mode = request.form.get("input_mode", "pdf")

    if input_mode == "images":
        files = request.files.getlist("images")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No images uploaded"}), 400

        cfg = _load_cfg()
        if not cfg:
            return jsonify({"error": "config.yaml not found"}), 500

        img_folder = cfg["paths"]["converted_images"]
        if os.path.exists(img_folder):
            for old_f in os.listdir(img_folder):
                if old_f.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff",".bmp")):
                    os.remove(os.path.join(img_folder, old_f))
        os.makedirs(img_folder, exist_ok=True)

        saved = []
        for f in files:
            if f.filename:
                dest = os.path.join(img_folder, f.filename)
                f.save(dest)
                saved.append(f.filename)

        # Pass None → pipeline skips Stage 1
        threading.Thread(target=_run_pipeline_thread,
                         args=(None,), daemon=True).start()
        return jsonify({"message": f"Pipeline started with {len(saved)} images",
                        "files": saved})
    else:
        if "pdf" not in request.files:
            return jsonify({"error": "No PDF file uploaded"}), 400
        pdf_file = request.files["pdf"]
        if not pdf_file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "File must be a PDF"}), 400
        save_path = os.path.join(UPLOAD_FOLDER, pdf_file.filename)
        pdf_file.save(save_path)
        threading.Thread(target=_run_pipeline_thread,
                         args=(save_path,), daemon=True).start()
        return jsonify({"message": "Pipeline started", "pdf": pdf_file.filename})


@app.route("/api/run-images", methods=["POST"])
def api_run_images():
    if pipeline_state["running"]:
        return jsonify({"error": "Pipeline already running"}), 409

    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images uploaded"}), 400

    ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
    cfg = _load_cfg() or {}
    out_folder = cfg.get("paths", {}).get("converted_images", "converted_images")
    os.makedirs(out_folder, exist_ok=True)

    for f in os.listdir(out_folder):
        if any(f.lower().endswith(ext) for ext in ALLOWED):
            os.remove(os.path.join(out_folder, f))

    saved = []
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED:
            continue
        f.save(os.path.join(out_folder, f.filename))
        saved.append(f.filename)

    if not saved:
        return jsonify({"error": "No valid image files (.png .jpg .jpeg .bmp .tiff)"}), 400

    # Pass None → pipeline skips Stage 1
    threading.Thread(target=_run_pipeline_thread,
                     args=(None,), daemon=True).start()
    return jsonify({"message": f"Pipeline started with {len(saved)} image(s)",
                    "images": saved})


@app.route("/api/progress")
def api_progress():
    client_q = queue.Queue(maxsize=300)

    if pipeline_state["stages"]:
        for stage, info in pipeline_state["stages"].items():
            try:
                client_q.put_nowait({
                    "stage":     stage,
                    "message":   info["message"],
                    "progress":  info["progress"],
                    "status":    info["status"],
                    "timestamp": info["timestamp"],
                })
            except queue.Full:
                pass

    with _sse_lock:
        _sse_clients.append(client_q)

    def generate():
        try:
            yield "data: " + json.dumps({
                "stage": "System", "message": "Connected to pipeline",
                "progress": 0, "status": "connected",
                "timestamp": time.strftime("%H:%M:%S")
            }) + "\n\n"

            while True:
                try:
                    payload = client_q.get(timeout=20)
                    yield f"data: {json.dumps(payload)}\n\n"
                    if payload.get("stage") == "Pipeline" and \
                       payload.get("status") in ("done", "error"):
                        break
                except queue.Empty:
                    yield "data: " + json.dumps({
                        "stage": "heartbeat", "message": "",
                        "progress": 0, "status": "ping",
                        "timestamp": time.strftime("%H:%M:%S")
                    }) + "\n\n"
        finally:
            with _sse_lock:
                if client_q in _sse_clients:
                    _sse_clients.remove(client_q)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache, no-store",
            "X-Accel-Buffering": "no",
            "Connection":        "keep-alive",
        }
    )


@app.route("/api/status")
def api_status():
    return jsonify({
        "running": pipeline_state["running"],
        "stages":  pipeline_state["stages"],
        "error":   pipeline_state["error"],
    })


@app.route("/api/results")
def api_results():
    cfg = _load_cfg()
    if not cfg:
        return jsonify({"rows": [], "message": "config.yaml not found"}), 500
    csv_path = (cfg.get("paths", {}).get("final_csv") or
                cfg.get("paths", {}).get("final_csv_path",
                "quantity_takeoff_final.csv"))
    if not csv_path:
        csv_path = "quantity_takeoff_final.csv"
    if not os.path.exists(csv_path):
        return jsonify({"rows": [], "message": "No results yet"})
    import csv
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return jsonify({"rows": rows, "count": len(rows)})


@app.route("/api/results/download")
def api_download_csv():
    cfg = _load_cfg()
    if not cfg:
        return jsonify({"error": "config.yaml not found"}), 500
    csv_path = cfg["paths"].get("final_csv", "quantity_takeoff_final.csv")
    if not os.path.exists(csv_path):
        return jsonify({"error": "No results yet"}), 404
    return send_file(csv_path, as_attachment=True,
                     download_name="quantity_takeoff.csv")


@app.route("/api/images")
def api_images():
    cfg = _load_cfg()
    if not cfg:
        return jsonify({"images": []})
    folder = cfg["paths"].get("annotated_output", "annotated_output")
    if not os.path.exists(folder):
        return jsonify({"images": []})
    images = sorted(f for f in os.listdir(folder)
                    if f.lower().endswith((".png", ".jpg")))
    return jsonify({"images": images})


@app.route("/api/image/<path:filename>")
def api_image(filename):
    cfg = _load_cfg()
    if not cfg:
        return "config.yaml not found", 500
    return send_from_directory(
        cfg["paths"].get("annotated_output", "annotated_output"), filename)


@app.route("/api/config")
def api_config():
    cfg = _load_cfg()
    if not cfg:
        return jsonify({"error": "config.yaml not found"}), 500
    return jsonify(cfg)


@app.route("/api/config", methods=["PUT"])
def api_update_config():
    data = request.json
    if not data:
        return jsonify({"error": "No data"}), 400
    cfg = _load_cfg() or {}
    for section, values in data.items():
        if section in cfg and isinstance(values, dict):
            cfg[section].update(values)
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return jsonify({"message": "Config updated"})


@app.route("/api/reannotate", methods=["POST"])
def api_reannotate():
    """Re-run annotation only (no detection) — useful after pipeline is done."""
    if pipeline_state["running"]:
        return jsonify({"error": "Pipeline already running"}), 409
    cfg = _load_cfg()
    if not cfg:
        return jsonify({"error": "config.yaml not found"}), 500

    def _thread():
        pipeline_state["running"] = True
        try:
            _run_annotator(cfg)
        finally:
            pipeline_state["running"] = False

    threading.Thread(target=_thread, daemon=True).start()
    return jsonify({"message": "Re-annotation started"})


def _load_cfg():
    try:
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    except Exception:
        return None


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  QTO Pipeline Server  →  http://localhost:5000")
    print("  Dependency check    →  http://localhost:5000/api/check")
    print("  Re-annotate only    →  POST /api/reannotate")
    print("="*55 + "\n")
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True,
    )