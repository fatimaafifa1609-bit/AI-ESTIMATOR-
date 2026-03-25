"""
QTO Pipeline Orchestrator
Connects: convert_pdf → YOLO detection → DINOv2 training → verification
All config read from config.yaml — no hardcoded paths.
"""

import os
import sys
import json
import csv
import time
import glob
import shutil
import yaml
from pathlib import Path
from typing import Callable, Optional

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def emit(callback: Optional[Callable], stage: str, message: str,
         progress: int = 0, status: str = "running"):
    """Send progress update to caller (web frontend or console)."""
    payload = {
        "stage": stage,
        "message": message,
        "progress": progress,
        "status": status,
        "timestamp": time.strftime("%H:%M:%S")
    }
    if callback:
        callback(payload)
    else:
        print(f"[{payload['timestamp']}] [{stage}] {message}")


# ══════════════════════════════════════════════════════════
#  STAGE 1 — PDF Conversion
# ══════════════════════════════════════════════════════════
def run_pdf_conversion(pdf_path: str, cfg: dict,
                       callback: Optional[Callable] = None) -> str:
    """Convert PDF pages to PNG images. Returns output folder path."""
    import fitz

    vector_scale = cfg["pdf_conversion"]["vector_scale"]
    raster_scale = cfg["pdf_conversion"]["raster_scale"]
    out_folder = cfg["paths"]["converted_images"]

    # پرانی images صاف کریں تاکہ نئی PDF کی images مکس نہ ہوں
    if os.path.exists(out_folder):
        old_files = [f for f in os.listdir(out_folder) if f.lower().endswith((".png",".jpg",".jpeg"))]
        for f in old_files:
            os.remove(os.path.join(out_folder, f))
        if old_files:
            emit(callback, "PDF Conversion", f"Cleared {len(old_files)} old images from previous run", 2)
    os.makedirs(out_folder, exist_ok=True)

    emit(callback, "PDF Conversion", f"Opening: {Path(pdf_path).name}", 5)

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    saved = []

    for i, page in enumerate(doc):
        drawings = page.get_drawings()
        text_content = page.get_text()
        is_vector = len(drawings) > 0 or len(text_content.strip()) > 0

        scale = vector_scale if is_vector else raster_scale
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat)

        image_name = f"page_{i + 1}.png"
        save_path = os.path.join(out_folder, image_name)
        pix.save(save_path)
        saved.append(save_path)

        pct = int(10 + (i / total_pages) * 90)
        kind = "vector" if is_vector else "raster"
        emit(callback, "PDF Conversion",
             f"Page {i+1}/{total_pages} — {kind} at {scale}x scale", pct)

    doc.close()
    emit(callback, "PDF Conversion",
         f"Done — {len(saved)} images saved to '{out_folder}'", 100, "done")
    return out_folder


# ══════════════════════════════════════════════════════════
#  STAGE 2 — YOLO Detection
# ══════════════════════════════════════════════════════════
def run_yolo_detection(image_folder: str, cfg: dict,
                       callback: Optional[Callable] = None):
    """Run tiled YOLO detection on all images. Saves raw_detections.json."""
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model_path    = cfg["paths"]["model_weights"]
    out_folder    = cfg["paths"]["detection_output"]
    raw_json_path = cfg["paths"]["raw_detections"]
    conf_thr      = cfg["detection"]["conf_threshold"]
    nms_thr       = cfg["detection"]["nms_threshold"]
    tile_size     = cfg["detection"]["tile_size"]
    overlap       = cfg["detection"]["overlap"]
    max_dim       = cfg["detection"]["max_dimension"]
    min_scale     = cfg["detection"]["min_scale"]

    os.makedirs(out_folder, exist_ok=True)

    emit(callback, "YOLO Detection", f"Loading model: {model_path}", 5)
    model = YOLO(model_path)
    emit(callback, "YOLO Detection", "Model loaded", 10)

    image_files = [f for f in os.listdir(image_folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    total = len(image_files)
    emit(callback, "YOLO Detection", f"Found {total} images", 12)

    def smart_resize(img):
        h, w = img.shape[:2]
        scale = max_dim / max(w, h)
        if w < max_dim and h < max_dim:
            scale = max(scale, min_scale)
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC), scale

    all_json = []
    global_csv = []

    for idx, img_name in enumerate(image_files):
        emit(callback, "YOLO Detection",
             f"Processing {img_name} ({idx+1}/{total})",
             int(12 + (idx / total) * 80))

        img_path = os.path.join(image_folder, img_name)
        original = cv2.imread(img_path)
        if original is None:
            continue

        working, scale = smart_resize(original)
        img_h, img_w = working.shape[:2]

        stride = int(tile_size * (1 - overlap))
        all_dets = []

        for y in range(0, img_h, stride):
            for x in range(0, img_w, stride):
                x2, y2 = min(x + tile_size, img_w), min(y + tile_size, img_h)
                tile = working[y:y2, x:x2]
                pad_h = tile_size - tile.shape[0]
                pad_w = tile_size - tile.shape[1]
                if pad_h > 0 or pad_w > 0:
                    tile = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w,
                                              cv2.BORDER_CONSTANT,
                                              value=(255, 255, 255))
                results = model(tile, conf=conf_thr, verbose=False)
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes.xywh.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                    for i in range(len(boxes)):
                        bx, by, bw, bh = boxes[i]
                        all_dets.append({
                            "x": int(bx + x), "y": int(by + y),
                            "w": int(bw), "h": int(bh),
                            "class": results[0].names[cls_ids[i]],
                            "conf": float(confs[i])
                        })

        final_dets = []
        if all_dets:
            for cls in set(d["class"] for d in all_dets):
                cls_dets = [d for d in all_dets if d["class"] == cls]
                boxes = [[d["x"], d["y"], d["w"], d["h"]] for d in cls_dets]
                confs_list = [d["conf"] for d in cls_dets]
                idxs = cv2.dnn.NMSBoxes(boxes, confs_list, conf_thr, nms_thr)
                if len(idxs) > 0:
                    for i in idxs.flatten():
                        final_dets.append(cls_dets[i])

        class_counts = {}
        for det in final_dets:
            class_counts[det["class"]] = class_counts.get(det["class"], 0) + 1
            global_csv.append({"Image Name": img_name,
                                "Symbol Type": det["class"],
                                "Quantity": 1})

        all_json.append({
            "image_name": img_name,
            "image_width": img_w,
            "image_height": img_h,
            "scale_used": round(scale, 3),
            "detections": final_dets
        })

    with open(raw_json_path, "w") as f:
        json.dump(all_json, f, indent=2)

    emit(callback, "YOLO Detection",
         f"Done — {sum(len(i['detections']) for i in all_json)} total detections",
         100, "done")
    return all_json


# ══════════════════════════════════════════════════════════
#  STAGE 3 — DINOv2 Training (automatic)
# ══════════════════════════════════════════════════════════
def _needs_training(cfg: dict) -> tuple[bool, str]:
    """
    Decide automatically whether training should run.
    Returns (should_train, reason_string).
    
    Rules:
      1. No weights file → must train.
      2. Weights exist but augmented_db was modified AFTER weights → retrain.
      3. Weights exist and are current → skip.
    """
    weights_path = cfg["paths"]["dino_weights"]
    aug_folder   = cfg["paths"]["augmented_db"]

    if not os.path.exists(weights_path):
        return True, "No weights file found — training required"

    weights_mtime = os.path.getmtime(weights_path)

    # Check if any file in augmented_db is newer than the weights
    if os.path.exists(aug_folder):
        for root, _, files in os.walk(aug_folder):
            for fname in files:
                fpath = os.path.join(root, fname)
                if os.path.getmtime(fpath) > weights_mtime:
                    return True, f"augmented_db updated after last training — retraining"

    age_hours = (time.time() - weights_mtime) / 3600
    return False, f"Weights are current (trained {age_hours:.1f}h ago) — skipping"


def run_training(cfg: dict, callback: Optional[Callable] = None):
    """Auto fine-tune DINOv2. Skips if weights are fresh; retrains if db changed."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    aug_folder  = cfg["paths"]["augmented_db"]
    save_path   = cfg["paths"]["dino_weights"]
    epochs      = cfg["training"]["epochs"]
    batch_size  = cfg["training"]["batch_size"]
    lr          = cfg["training"]["lr"]
    temp        = cfg["training"]["temperature"]
    unfreeze    = cfg["training"]["unfreeze_last"]
    warmup      = cfg["training"]["warmup_epochs"]

    should_train, reason = _needs_training(cfg)
    emit(callback, "DINOv2 Training", reason, 2)
    if not should_train:
        emit(callback, "DINOv2 Training", reason, 100, "done")
        return save_path

    emit(callback, "DINOv2 Training", "Starting fine-tuning...", 5)

    # Import training components from train_dino (same directory)
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from train_dino import SymbolDataset, DINOv2WithHead, SupConLoss
    except ImportError:
        emit(callback, "DINOv2 Training",
             "train_dino.py not found — place it alongside this file", 0, "error")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit(callback, "DINOv2 Training", f"Device: {device}", 8)

    dataset = SymbolDataset(aug_folder, img_size=98)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=0, drop_last=len(dataset) >= batch_size)

    model    = DINOv2WithHead(unfreeze_last=unfreeze).to(device)
    criterion = SupConLoss(temperature=temp)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    import numpy as np
    def lr_lambda(ep):
        if ep < warmup: return ep / max(warmup, 1)
        prog = (ep - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            embs = model(imgs)
            loss = criterion(embs, labels)
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        avg = float(np.mean(losses))

        pct = int(10 + (epoch / epochs) * 88)
        emit(callback, "DINOv2 Training",
             f"Epoch {epoch}/{epochs} — loss: {avg:.4f}", pct)

        if avg < best_loss:
            best_loss = avg
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "loss": best_loss,
                "cls_to_idx": dataset.cls_to_idx,
                "idx_to_cls": dataset.idx_to_cls,
            }, save_path)

        if avg < 0.01:
            break

    emit(callback, "DINOv2 Training",
         f"Done — best loss {best_loss:.4f}, saved to '{save_path}'",
         100, "done")
    return save_path


# ══════════════════════════════════════════════════════════
#  STAGE 4 — Verification + QTO
# ══════════════════════════════════════════════════════════
def run_verification(cfg: dict, callback: Optional[Callable] = None) -> dict:
    """Match YOLO detections to symbol DB via FAISS. Produces final CSV."""
    emit(callback, "Verification", "Importing verification engine...", 5)

    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from verification import (PreFilter, MultiVariantUpscaler,
                                   Embedder, FAISSIndex, build_sheet,
                                   make_panel)
    except ImportError:
        emit(callback, "Verification",
             "verification.py not found — place it alongside this file", 0, "error")
        return {}

    import cv2
    import numpy as np

    json_file      = cfg["paths"]["raw_detections"]
    image_folder   = cfg["paths"]["converted_images"]
    aug_folder     = cfg["paths"]["augmented_db"]
    weights        = cfg["paths"]["dino_weights"]
    upscaled_dir   = cfg["paths"]["upscaled_crops"]
    results_dir    = cfg["paths"]["results_folder"]
    annotated_dir  = cfg["paths"]["annotated_output"]
    cache_dir      = cfg["paths"]["embeddings_cache"]
    final_csv      = cfg["paths"]["final_csv"]
    sim_thr        = cfg["verification"]["sim_threshold"]
    low_thr        = cfg["verification"]["low_threshold"]
    target_sz      = cfg["verification"]["target_size"]
    ctx_margin     = cfg["verification"]["context_margin"]
    top_k          = cfg["verification"]["top_k"]

    for d in [upscaled_dir, results_dir, annotated_dir, cache_dir]:
        os.makedirs(d, exist_ok=True)

    emit(callback, "Verification", "Loading DINOv2 embedder...", 10)
    filt     = PreFilter()
    upscaler = MultiVariantUpscaler(target_sz)
    embedder = Embedder(weights)
    fidx     = FAISSIndex(embedder, aug_folder, cache_dir)
    fidx.build()
    emit(callback, "Verification", "FAISS index ready", 20)

    with open(json_file) as f:
        all_data = json.load(f)

    total_items = sum(len(item["detections"]) for item in all_data)
    done_count  = 0
    final_results = []
    csv_rows      = []
    all_panels    = []
    summary = {"verified": 0, "low_conf": 0, "rejected": 0, "filtered": 0}

    for item in all_data:
        img_name = item["image_name"]
        img_cv   = None
        for ext in ["", ".jpg", ".png"]:
            base = os.path.splitext(img_name)[0]
            p = os.path.join(image_folder, base + ext if ext else img_name)
            if os.path.exists(p):
                img_cv = cv2.imread(p)
                break
        if img_cv is None:
            emit(callback, "Verification", f"Image not found: {img_name}", 0, "warn")
            continue

        ih, iw = img_cv.shape[:2]
        sx = iw / item["image_width"]
        sy = ih / item["image_height"]
        vis = img_cv.copy()
        img_counts = {}

        for det in item["detections"]:
            cx, cy = det["x"] * sx, det["y"] * sy
            bw, bh = det["w"] * sx, det["h"] * sy
            yolo_label = det.get("class", "?")
            conf = det.get("conf", 1.0)

            x1 = int(max(0, cx - bw / 2)); y1 = int(max(0, cy - bh / 2))
            x2 = int(min(iw, cx + bw / 2)); y2 = int(min(ih, cy + bh / 2))
            if x2 <= x1 or y2 <= y1:
                continue

            M = ctx_margin
            crop = img_cv[max(0, y1 - M):min(ih, y2 + M),
                          max(0, x1 - M):min(iw, x2 + M)]
            if crop.size == 0:
                continue

            passed, reason = filt.check(crop)
            if not passed:
                summary["filtered"] += 1
                cv2.rectangle(vis, (x1, y1), (x2, y2), (80, 80, 80), 1)
                done_count += 1
                continue

            cname = f"{os.path.splitext(img_name)[0]}_{int(cx)}_{int(cy)}"
            best_img, best_score, best_var, matched_cls = \
                upscaler.best_variant(crop, embedder, fidx)

            cv2.imwrite(os.path.join(upscaled_dir, f"{cname}.jpg"), best_img)

            if best_score >= sim_thr:
                final_label, status, color = matched_cls, "verified", (0, 220, 0)
                summary["verified"] += 1
            elif best_score >= low_thr:
                final_label, status, color = matched_cls, "low_conf", (0, 165, 255)
                summary["low_conf"] += 1
            else:
                final_label, status, color = "REJECTED", "rejected", (0, 0, 180)
                summary["rejected"] += 1

            res = {
                "crop_id": cname, "image_name": img_name,
                "yolo_label": yolo_label, "matched_class": matched_cls,
                "final_label": final_label, "status": status,
                "best_score": round(best_score, 4),
                "variant_used": best_var, "bbox": [x1, y1, x2, y2],
                "yolo_conf": conf,
            }
            final_results.append(res)
            with open(os.path.join(results_dir, f"{cname}.json"), "w") as f:
                json.dump(res, f, indent=2)

            if final_label != "REJECTED":
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                lbl = f"{matched_cls[:14]} {best_score:.2f}"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                cv2.rectangle(vis, (x1, max(y1 - th - 6, 0)),
                              (x1 + tw + 4, max(y1 - 1, th + 5)), color, -1)
                cv2.putText(vis, lbl, (x1 + 2, max(y1 - 3, th + 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
                img_counts[final_label] = img_counts.get(final_label, 0) + 1
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 130), 1)

            all_panels.append(make_panel(
                crop, best_img, yolo_label,
                matched_cls or "NO_MATCH",
                best_score, status, best_var))

            done_count += 1
            if total_items > 0:
                pct = int(20 + (done_count / total_items) * 75)
                emit(callback, "Verification",
                     f"{img_name}: {final_label} ({best_score:.3f})", pct)

        cv2.imwrite(os.path.join(annotated_dir, f"ann_{img_name}"), vis)
        for sym, cnt in img_counts.items():
            csv_rows.append({"Image": img_name, "Symbol": sym, "Count": cnt})

    sheet = build_sheet(all_panels, cols=6)
    if sheet is not None:
        cv2.imwrite("contact_sheet.jpg", sheet)

    with open(os.path.join(results_dir, "summary.json"), "w") as f:
        json.dump(final_results, f, indent=2)

    with open(final_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Image", "Symbol", "Count"])
        w.writeheader()
        w.writerows(csv_rows)

    emit(callback, "Verification",
         f"Complete — V:{summary['verified']} L:{summary['low_conf']} "
         f"R:{summary['rejected']} F:{summary['filtered']}",
         100, "done")
    return {"summary": summary, "csv_rows": csv_rows,
            "final_results": final_results}


# ══════════════════════════════════════════════════════════
#  FULL PIPELINE RUNNER
# ══════════════════════════════════════════════════════════
def run_full_pipeline(pdf_path: str,
                      cfg_path: str ="Qto_Ai\config.yaml",
                      callback: Optional[Callable] = None) -> dict:
    """
    Run the complete QTO pipeline end-to-end.
    Training runs automatically — smart skip if weights are current.

    Args:
        pdf_path:  Path to the input PDF file
        cfg_path:  Path to config.yaml
        callback:  Function(dict) called on every progress update

    Returns:
        dict with keys: summary, csv_rows, annotated_folder
    """
    cfg = load_config(cfg_path)
    emit(callback, "Pipeline", "Starting QTO Pipeline", 0)

    # پرانے results صاف کریں
    for clear_path in [
        cfg["paths"].get("raw_detections", "raw_detections.json"),
        cfg["paths"].get("final_csv", "quantity_takeoff_final.csv"),
    ]:
        if os.path.exists(clear_path):
            os.remove(clear_path)
    for clear_dir in [
        cfg["paths"].get("annotated_output", "annotated_output"),
        cfg["paths"].get("results_folder", "matching_results"),
        cfg["paths"].get("upscaled_crops", "upscaled_crops"),
    ]:
        if os.path.exists(clear_dir):
            import shutil
            shutil.rmtree(clear_dir)
    emit(callback, "Pipeline", "Output folders cleared — fresh run", 1)

    # Stage 1 — PDF → images
    image_folder = run_pdf_conversion(pdf_path, cfg, callback)

    # Stage 2 — YOLO tiled detection
    run_yolo_detection(image_folder, cfg, callback)

    # Stage 3 — DINOv2 training DISABLED (train_dino.py نہیں چلانی)
    weights_path = cfg["paths"]["dino_weights"]
    if not os.path.exists(weights_path):
        emit(callback, "DINOv2 Training",
             f"ERROR: weights file نہیں ملی: {weights_path}", 0, "error")
        return {}
    emit(callback, "DINOv2 Training",
         f"Skipped — existing weights: {weights_path}", 100, "done")

    # Stage 4 — FAISS verification + QTO counts
    result = run_verification(cfg, callback)

    emit(callback, "Pipeline",
         f"Pipeline complete — CSV: {cfg['paths']['final_csv']}", 100, "done")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="QTO Pipeline Runner")
    parser.add_argument("pdf", help="Path to input PDF")
    parser.add_argument("--config", default="Qto_Ai\config.yaml")
    args = parser.parse_args()
    run_full_pipeline(args.pdf, args.config)