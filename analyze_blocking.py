import csv
import math
import os
from collections import defaultdict
from typing import Dict, List, Tuple


def fit_line(points: List[Tuple[float, float]]) -> Tuple[float, float]:
    # Simple least squares y = ax + b
    n = len(points)
    if n < 2:
        return float('nan'), float('nan')
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] * p[0] for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    denom = (n * sxx - sx * sx)
    if denom == 0:
        return float('inf'), points[0][1]  # vertical-like
    a = (n * sxy - sx * sy) / denom
    b = (sy - a * sx) / n
    return a, b


def point_line_distance(a: float, b: float, x: float, y: float) -> float:
    # distance from (x,y) to y = ax + b
    # |ax - y + b| / sqrt(a^2 + 1)
    if math.isinf(a):
        # vertical line x = const stored in b
        return abs(x - b)
    return abs(a * x - y + b) / math.sqrt(a * a + 1)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze blocking behavior from detection CSV log")
    parser.add_argument("--log", default=os.path.join("logs", "detections.csv"), help="CSV produced by detect_roi.py")
    parser.add_argument("--out", default=os.path.join("logs", "blocking.csv"), help="Output CSV of potential blocking events")
    parser.add_argument("--person-min-samples", type=int, default=5, help="Min detections per person track to fit a line")
    parser.add_argument("--car-dist-thresh", type=float, default=30.0, help="Max pixel distance from person path to consider blocking")
    parser.add_argument("--car-ahead-dx", type=float, default=40.0, help="Car must be ahead of person by at least this many pixels in x (path direction)")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"Log not found: {args.log}")
        return

    # Load detections grouped by frame index
    frames: Dict[int, List[dict]] = defaultdict(list)
    with open(args.log, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row['index'])
            frames[idx].append(row)

    # Naive person tracking by nearest neighbor across frames
    tracks: Dict[int, List[Tuple[float, float, int]]] = defaultdict(list)  # track_id -> list of (cx, cy, frame_idx)
    next_track_id = 1
    last_positions: List[Tuple[float, float, int]] = []  # (cx, cy, track_id)

    for frame_idx in sorted(frames.keys()):
        persons = []
        cars = []
        for r in frames[frame_idx]:
            cx = float(r['cx']); cy = float(r['cy'])
            if r['class'] == 'person':
                persons.append((cx, cy))
            elif r['class'] == 'car':
                cars.append((cx, cy))

        assigned = set()
        # associate current persons to last_positions
        for (cx, cy) in persons:
            best_tid = None
            best_dist = 1e9
            for (lx, ly, tid) in last_positions:
                d = math.hypot(cx - lx, cy - ly)
                if d < best_dist and d < 50:  # threshold for continuity
                    best_dist = d
                    best_tid = tid
            if best_tid is None:
                best_tid = next_track_id
                next_track_id += 1
            tracks[best_tid].append((cx, cy, frame_idx))
            assigned.add(best_tid)

        # update last positions with assigned current persons
        new_last = []
        for tid in assigned:
            cx, cy, _ = tracks[tid][-1]
            new_last.append((cx, cy, tid))
        last_positions = new_last

    # Analyze each track: fit line and find cars near and ahead
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write("track_id,num_points,a,b,frame_idx,car_cx,car_cy,dist_to_path,ahead_dx\n")

        for tid, pts in tracks.items():
            if len(pts) < args.person_min_samples:
                continue
            path_points = [(x, y) for (x, y, _) in pts]
            a, b = fit_line(path_points)
            # Use direction from first->last point
            sx, sy, sframe = pts[0]
            ex, ey, eframe = pts[-1]
            dirx = ex - sx
            diry = ey - sy
            if abs(dirx) + abs(diry) < 1e-3:
                continue

            # Re-scan frames for cars near path
            for frame_idx in range(int(sframe), int(eframe) + 1):
                if frame_idx not in frames:
                    continue
                for r in frames[frame_idx]:
                    if r['class'] != 'car':
                        continue
                    cx = float(r['cx']); cy = float(r['cy'])
                    dist = point_line_distance(a, b, cx, cy)
                    # project car relative to start->end direction
                    ahead_dx = (cx - sx) * (dirx / (abs(dirx) + 1e-6))  # sign along x direction
                    if dist <= args.car_dist_thresh and ahead_dx >= args.car_ahead_dx:
                        f.write(f"{tid},{len(pts)},{a:.6f},{b:.6f},{frame_idx},{cx:.1f},{cy:.1f},{dist:.1f},{ahead_dx:.1f}\n")


if __name__ == "__main__":
    main()


