"""
QTO Annotator
=============
Post-processing module for Quantity Take-Off pipeline.

Takes verified detections and produces:
  1. Hollow bounding boxes per symbol (unique color per label)
  2. Label text above each box
  3. Side panel on the RIGHT with:
       [colored square]  Label Name  :  Count
  4. Filters out detections with confidence < 0.5
  5. Returns final annotated image (NumPy BGR array)

Usage:
    from annotator import annotate_image
    result = annotate_image(image_bgr, detections)
    cv2.imwrite("output.jpg", result)

Detection format expected:
    [{"label": "duplex", "bbox": [x1, y1, x2, y2], "confidence": 0.92}, ...]
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple

# ──────────────────────────────────────────────────────────
#  VISUALLY DISTINCT COLOR PALETTE  (BGR for OpenCV)
# ──────────────────────────────────────────────────────────
_PALETTE_BGR = [
    (220,  60,  60),   # red
    ( 60, 180,  75),   # green
    ( 66, 133, 244),   # blue
    (255, 165,   0),   # orange
    (170,  50, 220),   # purple
    ( 60, 210, 210),   # teal
    (220, 180,   0),   # yellow
    (220, 100, 180),   # pink
    (100, 180, 255),   # sky blue
    ( 80, 220, 130),   # mint
    (180,  80,  50),   # brown
    (255, 200,  80),   # light orange
    (130,  60, 200),   # violet
    ( 60, 220, 180),   # aqua
    (230, 130,  60),   # amber
    (100, 100, 220),   # indigo
    (200,  60, 120),   # rose
    ( 60, 160, 100),   # forest
    (220, 220,  80),   # lime
    (180, 140, 100),   # tan
]

_label_color_map: Dict[str, Tuple[int, int, int]] = {}
_color_idx = 0


def _get_color(label: str) -> Tuple[int, int, int]:
    """Return a consistent BGR color for a given label."""
    global _color_idx
    if label not in _label_color_map:
        _label_color_map[label] = _PALETTE_BGR[_color_idx % len(_PALETTE_BGR)]
        _color_idx += 1
    return _label_color_map[label]


def _reset_colors():
    """Reset color map (call at start of each image batch if desired)."""
    global _color_idx
    _label_color_map.clear()
    _color_idx = 0


# ──────────────────────────────────────────────────────────
#  FONT HELPERS
# ──────────────────────────────────────────────────────────
_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.45
_FONT_THICK = 1


def _text_size(text: str) -> Tuple[int, int]:
    (w, h), _ = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICK)
    return w, h


# ──────────────────────────────────────────────────────────
#  SIDE PANEL BUILDER
# ──────────────────────────────────────────────────────────
_PANEL_PAD      = 16    # padding inside panel
_PANEL_SQ       = 14    # colored square size
_PANEL_ROW_H    = 28    # row height
_PANEL_MIN_W    = 190   # minimum panel width


def _build_side_panel(counts: Dict[str, int], img_h: int) -> np.ndarray:
    """
    Build a vertical white side panel:
      [colored square]  Label  :  Count
    Panel height matches the image height.
    """
    if not counts:
        # Empty panel — narrow white strip
        panel = np.ones((img_h, 20, 3), dtype=np.uint8) * 245
        return panel

    # Measure widths
    max_label_w = max(_text_size(f"  {label}")[0] for label in counts)
    max_count_w = max(_text_size(f": {count}")[0]  for _, count in counts.items())
    panel_w = max(
        _PANEL_MIN_W,
        _PANEL_PAD * 3 + _PANEL_SQ + max_label_w + max_count_w + 8
    )

    # Panel height — at least image height, expand if many labels
    needed_h = _PANEL_PAD * 2 + len(counts) * _PANEL_ROW_H + 30  # 30 for title
    panel_h  = max(img_h, needed_h)

    panel = np.ones((panel_h, panel_w, 3), dtype=np.uint8) * 252  # near-white

    # Thin left border
    panel[:, 0:2] = 180

    # Title
    title = "SYMBOLS DETECTED"
    tw, th = _text_size(title)
    cv2.putText(panel, title,
                (_PANEL_PAD, _PANEL_PAD + th + 2),
                _FONT, 0.38, (60, 60, 60), 1, cv2.LINE_AA)

    # Divider
    y_div = _PANEL_PAD + th + 10
    cv2.line(panel, (_PANEL_PAD, y_div),
             (panel_w - _PANEL_PAD, y_div), (200, 200, 200), 1)

    # Rows
    y = y_div + _PANEL_PAD
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        color = _get_color(label)

        # Colored square
        sq_x1, sq_y1 = _PANEL_PAD, y
        sq_x2 = sq_x1 + _PANEL_SQ
        sq_y2 = sq_y1 + _PANEL_SQ
        cv2.rectangle(panel, (sq_x1, sq_y1), (sq_x2, sq_y2), color, -1)
        cv2.rectangle(panel, (sq_x1, sq_y1), (sq_x2, sq_y2),
                      tuple(max(0, c-40) for c in color), 1)

        # Label text
        lbl_x = sq_x2 + 8
        lbl_y = y + _PANEL_SQ - 2
        cv2.putText(panel, label, (lbl_x, lbl_y),
                    _FONT, _FONT_SCALE, (30, 30, 30), _FONT_THICK, cv2.LINE_AA)

        # Count
        count_str = f": {count}"
        lbl_w, _ = _text_size(label)
        cv2.putText(panel, count_str,
                    (lbl_x + lbl_w + 4, lbl_y),
                    _FONT, _FONT_SCALE, (80, 80, 80), _FONT_THICK, cv2.LINE_AA)

        y += _PANEL_ROW_H

    # Total divider + total row
    cv2.line(panel, (_PANEL_PAD, y), (panel_w - _PANEL_PAD, y), (200, 200, 200), 1)
    total = sum(counts.values())
    cv2.putText(panel, f"Total  :  {total}",
                (_PANEL_PAD, y + 18),
                _FONT, 0.45, (30, 30, 30), 1, cv2.LINE_AA)

    return panel


# ──────────────────────────────────────────────────────────
#  MAIN PUBLIC FUNCTION
# ──────────────────────────────────────────────────────────
def annotate_image(
    image_bgr: np.ndarray,
    detections: List[Dict],
    conf_threshold: float = 0.50,
    box_thickness: int = 2,
    show_confidence: bool = False,
) -> np.ndarray:
    """
    Annotate an image with bounding boxes and a side panel.

    Parameters
    ----------
    image_bgr      : BGR image as NumPy array
    detections     : list of dicts with keys:
                       label      (str)
                       bbox       ([x1, y1, x2, y2] in pixel coords)
                       confidence (float 0-1)
    conf_threshold : detections below this are ignored (default 0.5)
    box_thickness  : hollow rectangle stroke width (default 2)
    show_confidence: append confidence % to label text (default False)

    Returns
    -------
    Annotated BGR image with side panel.
    """
    img = image_bgr.copy()
    ih, iw = img.shape[:2]

    # Filter by confidence
    valid = [d for d in detections if d.get("confidence", 1.0) >= conf_threshold]

    if not valid:
        # No detections — return image with centered message
        msg = "No symbols detected"
        tw, th = _text_size(msg)
        cv2.putText(img, msg,
                    ((iw - tw) // 2, (ih + th) // 2),
                    _FONT, 1.0, (100, 100, 100), 2, cv2.LINE_AA)
        return img

    # Count per label
    counts: Dict[str, int] = {}
    for det in valid:
        lbl = det.get("label", "unknown")
        counts[lbl] = counts.get(lbl, 0) + 1

    # Ensure colors are pre-assigned in count order (most frequent = first color)
    for lbl in sorted(counts, key=lambda x: -counts[x]):
        _get_color(lbl)

    # Draw bounding boxes
    for det in valid:
        lbl  = det.get("label", "unknown")
        conf = det.get("confidence", 1.0)
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]

        # Clamp to image bounds
        x1 = max(0, min(x1, iw - 1))
        y1 = max(0, min(y1, ih - 1))
        x2 = max(0, min(x2, iw - 1))
        y2 = max(0, min(y2, ih - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        color = _get_color(lbl)

        # Hollow rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thickness)

        # Label text background + text above box
        label_text = f"{lbl} {int(conf*100)}%" if show_confidence else lbl
        tw, th = _text_size(label_text)
        txt_x = x1
        txt_y = y1 - 5

        # Keep text inside image
        if txt_y - th - 2 < 0:
            txt_y = y2 + th + 5

        # Small filled background rect for readability
        cv2.rectangle(img,
                      (txt_x - 1,  txt_y - th - 3),
                      (txt_x + tw + 2, txt_y + 2),
                      color, -1)

        # White text on colored background
        cv2.putText(img, label_text,
                    (txt_x, txt_y),
                    _FONT, _FONT_SCALE, (255, 255, 255),
                    _FONT_THICK, cv2.LINE_AA)

    # Build side panel
    panel = _build_side_panel(counts, ih)

    # If panel is taller than image, pad the image vertically
    if panel.shape[0] > ih:
        pad = panel.shape[0] - ih
        img = cv2.copyMakeBorder(img, 0, pad, 0, 0,
                                  cv2.BORDER_CONSTANT, value=(245, 245, 245))

    # Concatenate image + panel horizontally
    annotated = np.hstack([img, panel])
    return annotated


# ──────────────────────────────────────────────────────────
#  PIPELINE INTEGRATION HELPER
# ──────────────────────────────────────────────────────────
def annotate_from_pipeline_results(
    image_bgr: np.ndarray,
    pipeline_detections: List[Dict],
    conf_threshold: float = 0.50,
) -> np.ndarray:
    """
    Adapter for pipeline_orchestrator / verification.py output format.

    Pipeline verification produces dicts like:
        {
          "final_label": "duplex",
          "status":      "verified",
          "best_score":  0.87,
          "bbox":        [x1, y1, x2, y2],
          "yolo_conf":   0.72
        }

    This converts them to the standard annotator format and calls annotate_image().
    Only 'verified' and 'low_conf' detections are drawn.
    """
    converted = []
    for det in pipeline_detections:
        status = det.get("status", "")
        if status not in ("verified", "low_conf"):
            continue
        label = det.get("final_label") or det.get("matched_class") or det.get("yolo_label", "unknown")
        if label in (None, "REJECTED", ""):
            continue
        converted.append({
            "label":      label,
            "bbox":       det.get("bbox", [0, 0, 0, 0]),
            "confidence": det.get("best_score", det.get("yolo_conf", 1.0)),
        })

    return annotate_image(image_bgr, converted, conf_threshold)


# ──────────────────────────────────────────────────────────
#  STANDALONE TEST
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Quick visual test with synthetic detections
    test_img = np.ones((600, 800, 3), dtype=np.uint8) * 240

    test_detections = [
        {"label": "duplex",       "bbox": [ 50,  50, 150, 130], "confidence": 0.92},
        {"label": "duplex",       "bbox": [200,  60, 290, 140], "confidence": 0.88},
        {"label": "gfci",         "bbox": [350,  40, 430, 120], "confidence": 0.78},
        {"label": "smoke_detect", "bbox": [ 80, 200, 170, 280], "confidence": 0.95},
        {"label": "panel",        "bbox": [300, 180, 450, 350], "confidence": 0.61},
        {"label": "duplex",       "bbox": [500, 100, 590, 180], "confidence": 0.82},
        {"label": "gfci",         "bbox": [550, 300, 640, 380], "confidence": 0.45},  # below threshold — filtered
        {"label": "junction_box", "bbox": [100, 400, 200, 480], "confidence": 0.73},
        {"label": "smoke_detect", "bbox": [400, 420, 490, 500], "confidence": 0.89},
    ]

    result = annotate_image(test_img, test_detections, conf_threshold=0.50)
    out_path = "annotator_test_output.jpg"
    cv2.imwrite(out_path, result)
    print(f"Test output saved: {out_path}  ({result.shape[1]}x{result.shape[0]}px)")
    print(f"Filtered 1 detection (conf=0.45 < 0.50)")