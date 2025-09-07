import os
import glob
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def point_in_polygon(point: Tuple[int, int], polygon_pts: List[Tuple[int, int]]) -> bool:
    # Use OpenCV's pointPolygonTest for robustness
    cnt = np.array(polygon_pts, dtype=np.int32)
    x, y = point
    return cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0


def parse_points(points_str: str, expected_min: int = 3) -> List[Tuple[float, float]]:
    parts = [s for s in points_str.strip().split(";") if s]
    if len(parts) < expected_min:
        raise ValueError(f"Expected at least {expected_min} points like x1,y1;... Got {len(parts)}")
    pts: List[Tuple[float, float]] = []
    for p in parts:
        xs, ys = p.split(",")
        pts.append((float(xs), float(ys)))
    return pts


def to_abs_polygon(norm_pts: List[Tuple[float, float]], width: int, height: int) -> List[Tuple[int, int]]:
    return [(int(nx * width), int(ny * height)) for nx, ny in norm_pts]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Detect people/vehicles inside polygon (3-8 pts) ROI on images")
    parser.add_argument("--input", default="snapshots", help="Input images directory")
    parser.add_argument("--output", default="annotated", help="Output directory for annotated images")
    parser.add_argument("--risk", default="risk", help="Directory to save frames where person AND car are both inside ROI")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tri", type=str, help="Triangle in pixels: x1,y1;x2,y2;x3,y3")
    group.add_argument("--tri-norm", type=str, help="Triangle normalized (0-1): x1,y1;x2,y2;x3,y3")
    group.add_argument("--poly", type=str, help="Polygon (e.g., 4-point) in pixels: x1,y1;...;xN,yN")
    group.add_argument("--poly-norm", type=str, help="Polygon normalized (0-1): x1,y1;...;xN,yN")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model weights")
    # Logging of detections for downstream tracking/analysis
    parser.add_argument("--log", default=os.path.join("logs", "detections.csv"), help="CSV file to append per-image detections")
    # Class-specific and anti-false-positive controls
    parser.add_argument("--person-conf", type=float, default=0.55, help="Min confidence for person class")
    parser.add_argument("--person-min-hfrac", type=float, default=0.15, help="Min person box height as fraction of image height")
    parser.add_argument("--person-min-ar", type=float, default=1.2, help="Min person aspect ratio (h/w) to keep")
    # Optional ignore zone to mask ground markings or areas
    parser.add_argument("--ignore-poly", type=str, help="Ignore polygon in pixels: x1,y1;...;xN,yN")
    parser.add_argument("--ignore-poly-norm", type=str, help="Ignore polygon normalized (0-1): x1,y1;...;xN,yN")
    # Optional background baseline image to suppress static artifacts
    parser.add_argument("--background", type=str, help="Path to background baseline image (same scene)")
    parser.add_argument("--bg-thresh", type=float, default=15.0, help="Mean abs-diff threshold inside box to accept (higher = more change)")
    parser.add_argument("--bg-ksize", type=int, default=5, help="Gaussian blur kernel size used on diff")
    parser.add_argument("--bg-apply-to", type=str, default="person", help="Comma list of classes to filter by background (e.g., person,car)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.risk, exist_ok=True)

    model = YOLO(args.model)
    allowed = {"person", "car", "bus", "truck", "motorcycle", "bicycle"}

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        images.extend(glob.glob(os.path.join(args.input, ext)))
    images.sort()
    if not images:
        print(f"No images found in {args.input}")
        return

    # Prepare background if provided
    bg_img = None
    if args.background and os.path.exists(args.background):
        bg_img = cv2.imread(args.background)
        if bg_img is None:
            print(f"Warning: failed to read background image: {args.background}")
            bg_img = None

    bg_classes = {c.strip() for c in args.bg_apply_to.split(',') if c.strip()}

    # Prepare detector log
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    write_header = not os.path.exists(args.log)
    if write_header:
        with open(args.log, 'w', encoding='utf-8') as f:
            f.write("index,filename,timestamp,class,conf,cx,cy,x1,y1,x2,y2\n")

    def parse_timestamp_from_name(name: str) -> str:
        # Try to extract like YYYYMMDD_HHMMSS or a sequence of digits
        base = os.path.basename(name)
        # common pattern snapshot_YYYYMMDD_HHMMSS_counter
        import re
        m = re.search(r"(20\d{6}[_-]\d{6})", base)
        if m:
            return m.group(1)
        m2 = re.search(r"(\d{10,})", base)
        if m2:
            return m2.group(1)
        return ""

    for i, path in enumerate(images, 1):
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]

        # Compute background difference map if background exists
        diff_map = None
        if bg_img is not None:
            if bg_img.shape[:2] != (h, w):
                bg_resized = cv2.resize(bg_img, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                bg_resized = bg_img
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bg_gray = cv2.cvtColor(bg_resized, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, bg_gray)
            if args.bg_ksize and args.bg_ksize > 1 and args.bg_ksize % 2 == 1:
                diff = cv2.GaussianBlur(diff, (args.bg_ksize, args.bg_ksize), 0)
            diff_map = diff.astype('float32')

        if args.poly:
            poly_abs = [(int(x), int(y)) for x, y in parse_points(args.poly, expected_min=3)]
        elif args.poly_norm:
            poly_norm = parse_points(args.poly_norm, expected_min=3)
            poly_abs = to_abs_polygon(poly_norm, w, h)
        elif args.tri:
            poly_abs = [(int(x), int(y)) for x, y in parse_points(args.tri, expected_min=3)]
        elif args.tri_norm:
            tri_norm = parse_points(args.tri_norm, expected_min=3)
            poly_abs = to_abs_polygon(tri_norm, w, h)
        else:
            # Default triangular ROI
            poly_abs = [(int(0.05 * w), int(0.95 * h)), (int(0.95 * w), int(0.95 * h)), (int(0.5 * w), int(0.3 * h))]

        # Build ignore polygon if provided
        ignore_abs = None
        if args.ignore_poly:
            ignore_abs = [(int(x), int(y)) for x, y in parse_points(args.ignore_poly, expected_min=3)]
        elif args.ignore_poly_norm:
            ign_norm = parse_points(args.ignore_poly_norm, expected_min=3)
            ignore_abs = to_abs_polygon(ign_norm, w, h)

        results = model(img)
        res = results[0]

        cv2.polylines(img, [np.array(poly_abs, dtype=int)], True, (0, 255, 255), 2)

        kept = 0
        person_in_roi = False
        car_in_roi = False
        # For logging
        detections_rows = []
        for box, cls_idx, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            if conf < args.conf:
                continue
            name = res.names[int(cls_idx)]
            if name not in allowed:
                continue
            x1, y1, x2, y2 = box.astype(int)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            # Optional ignore zone filter
            if ignore_abs is not None and point_in_polygon((cx, cy), ignore_abs):
                continue

            # Additional filters for person to reduce ground-marker false positives
            if name == "person":
                if conf < args.person_conf:
                    continue
                box_h = max(1, y2 - y1)
                box_w = max(1, x2 - x1)
                if (box_h / float(h)) < args.person_min_hfrac:
                    continue
                if (box_h / float(box_w)) < args.person_min_ar:
                    continue

            # Background-based suppression for selected classes
            if diff_map is not None and name in bg_classes:
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(w, x2), min(h, y2)
                if x2c > x1c and y2c > y1c:
                    roi = diff_map[y1c:y2c, x1c:x2c]
                    mean_diff = float(roi.mean())
                    if mean_diff < args.bg_thresh:
                        # Very static region, likely ground marking; skip
                        continue

            if point_in_polygon((cx, cy), poly_abs):
                kept += 1
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.circle(img, (cx, cy), 3, (0, 200, 0), -1)
                cv2.putText(img, f"{name} {conf:.2f}", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
                # Track risk condition flags
                if name == "person":
                    person_in_roi = True
                elif name == "car":
                    car_in_roi = True
                # Append to rows
                detections_rows.append((name, float(conf), cx, cy, x1, y1, x2, y2))

        out_path = os.path.join(args.output, os.path.basename(path))
        cv2.imwrite(out_path, img)
        # Append detections to CSV log
        if detections_rows:
            ts = parse_timestamp_from_name(path)
            with open(args.log, 'a', encoding='utf-8') as f:
                for (nm, cval, cxv, cyv, bx1, by1, bx2, by2) in detections_rows:
                    f.write(f"{i},{os.path.basename(path)},{ts},{nm},{cval:.4f},{cxv},{cyv},{bx1},{by1},{bx2},{by2}\n")
        # Save to risk folder if both conditions met
        if person_in_roi and car_in_roi:
            risk_path = os.path.join(args.risk, os.path.basename(path))
            cv2.imwrite(risk_path, img)
            print(f"[{i}/{len(images)}] {os.path.basename(path)} -> {out_path} (kept {kept}) | RISK saved: {risk_path}")
        else:
            print(f"[{i}/{len(images)}] {os.path.basename(path)} -> {out_path} (kept {kept})")


if __name__ == "__main__":
    main()
    # cmd to run the script
    # python detect_roi.py --input snapshots --output annotated --risk risk   --poly-norm "0.00,0.52;0.55,0.66;0.56,0.40;0.07,0.29"   --log logs/detections.csv --conf 0.4 
    # --person-conf 0.7 --person-min-hfrac 0.2 --person-min-ar 1.4
    # detect violation
    # python analyze_blocking.py --log logs/detections.csv --out logs/blocking.csv --person-min-samples 5 --car-dist-thresh 30 --car-ahead-dx 40

