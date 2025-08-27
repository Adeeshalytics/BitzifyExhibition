#!/usr/bin/env python3
"""
Door / Line Counter with YOLOv8 + ByteTrack + PostgreSQL logging

ENV (.env or process):
  DB_DSN        = "dbname=crowd user=crowd password=crowd host=127.0.0.1 port=5432"
  CAMERA_ID     = "entrance-1"
  EXPECTED_DIR  = "A->B"  # or "B->A" or "" to disable wrong-way flag

Usage example:
  python counter.py --src your_video.mp4 --line 0.1,0.5,0.9,0.5 --device 0 --imgsz 640
"""

import os, cv2, time, math, argparse, numpy as np
from ultralytics import YOLO
import ultralytics  # for robust tracker yaml path

import psycopg2
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

DB_DSN       = os.getenv("DB_DSN", "dbname=crowd user=crowd password=crowd host=127.0.0.1 port=5432")
CAMERA_ID    = os.getenv("CAMERA_ID", "entrance-1")
EXPECTED_DIR = os.getenv("EXPECTED_DIR", "A->B")  # "A->B", "B->A", or ""


# ---------------- Geometry helpers ----------------
def _orient(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def _on_seg(a, b, p):
    return (min(a[0], b[0]) - 1e-6 <= p[0] <= max(a[0], b[0]) + 1e-6 and
            min(a[1], b[1]) - 1e-6 <= p[1] <= max(a[1], b[1]) + 1e-6)

def _segs_intersect(p1, p2, q1, q2):
    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    if (o1*o2 < 0) and (o3*o4 < 0):
        return True
    if o1 == 0 and _on_seg(p1, p2, q1): return True
    if o2 == 0 and _on_seg(p1, p2, q2): return True
    if o3 == 0 and _on_seg(q1, q2, p1): return True
    if o4 == 0 and _on_seg(q1, q2, p2): return True
    return False

def _signed_side(p, A, B, tol_px=3):
    num = abs((B[0]-A[0])*(p[1]-A[1]) - (B[1]-A[1])*(p[0]-A[0]))
    den = math.hypot(B[0]-A[0], B[1]-A[1]) + 1e-6
    if (num / den) < tol_px:
        return 0
    s = _orient(A, B, p)
    return 1 if s > 0 else -1


# ---------------- Robust line counter --------------
class LineCross:
    """
    Counts when the track path (prev_center -> center) crosses the finite line AB.
    Uses a tolerance band to avoid jitter and a per-track cooldown to prevent bouncing.
    """
    def __init__(self, A, B, tol_px=4, cooldown_s=0.8):
        self.A, self.B = A, B
        self.tol_px = tol_px
        self.cooldown_s = cooldown_s
        self.prev_center = {}   # tid -> (x,y)
        self.prev_sign   = {}   # tid -> {-1,0,1}
        self.cool_until  = {}   # tid -> ts

    def update(self, tid, center, now):
        A, B = self.A, self.B
        prev_c = self.prev_center.get(tid, None)
        prev_s = self.prev_sign.get(tid, 0)

        cur_s = _signed_side(center, A, B, self.tol_px)

        # store for next frame
        self.prev_center[tid] = center
        self.prev_sign[tid]   = cur_s

        if prev_c is None:
            return None
        if self.cool_until.get(tid, 0) > now:
            return None

        crossed = _segs_intersect(prev_c, center, A, B)
        if (prev_s != 0 and cur_s != 0 and prev_s != cur_s):
            crossed = True
        if not crossed:
            return None

        # direction
        direction = None
        if prev_s != 0 and cur_s != 0 and prev_s != cur_s:
            direction = 'A->B' if (prev_s > 0 and cur_s < 0) else 'B->A'
        else:
            dx, dy = center[0]-prev_c[0], center[1]-prev_c[1]
            probe = (center[0] + 0.1*dx, center[1] + 0.1*dy)
            probe_s = _signed_side(probe, A, B, self.tol_px)
            base = cur_s if cur_s != 0 else prev_s
            if base != 0 and probe_s != 0 and base != probe_s:
                direction = 'A->B' if (base > 0 and probe_s < 0) else 'B->A'
        if direction is None:
            return None

        self.cool_until[tid] = now + self.cooldown_s
        return direction


# ---------------- Utilities ------------------------
def parse_line(line_str, w, h):
    ax, ay, bx, by = map(float, line_str.split(","))
    return (int(ax*w), int(ay*h)), (int(bx*w), int(by*h))


# ---------------- DB helpers -----------------------
_conn = None  # global, reused

def _db_connect():
    global _conn
    if _conn is None:
        try:
            _conn = psycopg2.connect(DB_DSN)
            _conn.autocommit = True
            print("[DB] connected")
        except Exception as e:
            _conn = None
            print("[DB] connection error:", e)
    return _conn

def _db_insert_event(camera_id, occurred_at, direction, wrong_way, track_id, confidence=0.0):
    conn = _db_connect()
    if conn is None:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO line_cross_events
                    (camera_id, occurred_at, direction, wrong_way, track_id, confidence)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (camera_id, occurred_at, direction, wrong_way, track_id, float(confidence)))
    except Exception as e:
        print("[DB] insert error:", e)

def _db_close():
    global _conn
    if _conn is not None:
        try:
            _conn.close()
            print("[DB] closed")
        except Exception:
            pass
        _conn = None


# ---------------- Main (no frame skipping) ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="RTSP url or video file")
    ap.add_argument("--line", default="0.1,0.5,0.9,0.5", help="Ax,Ay,Bx,By (0..1)")
    ap.add_argument("--device", default=None, help="'cpu' or '0' for GPU")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    ap.add_argument("--conf", type=float, default=0.45, help="confidence threshold")
    ap.add_argument("--half", action="store_true", help="half precision (GPU only)")
    ap.add_argument("--disp-w", type=int, default=1280, help="max display width (keeps aspect)")
    ap.add_argument("--nodraw", action="store_true", help="don’t draw (faster)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.src)
    if not cap.isOpened():
        raise SystemExit("Cannot open video/camera")

    ok, first = cap.read()
    if not ok:
        raise SystemExit("Cannot read first frame")

    H, W = first.shape[:2]
    scale = min(1.0, args.disp_w / float(W))
    disp_w, disp_h = int(W*scale), int(H*scale)

    # line on resized frame
    A0, B0 = parse_line(args.line, W, H)
    A = (int(A0[0]*scale), int(A0[1]*scale)) if scale < 1.0 else A0
    B = (int(B0[0]*scale), int(B0[1]*scale)) if scale < 1.0 else B0

    # tolerance ~0.3% of frame dimension
    tol_px = max(3, int(0.003 * max(disp_w, disp_h)))

    # tracker config (robust path)
    tracker_yaml = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "bytetrack.yaml")

    # YOLO model
    model = YOLO("yolov8n.pt")
    track_kwargs = dict(
        persist=True,
        tracker=tracker_yaml,
        conf=args.conf,
        imgsz=args.imgsz,
        classes=[0],     # person
        verbose=False,
    )
    if args.device is not None:
        track_kwargs["device"] = args.device
    if args.half:
        track_kwargs["half"] = True  # GPU only

    # init DB lazily on first insert; or pre-connect here if you prefer:
    # _db_connect()

    lc = LineCross(A, B, tol_px=tol_px, cooldown_s=0.8)
    in_count = out_count = 0

    print("[INFO] Processing every frame (no skipping). Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # resize (consistent working size)
            proc = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            # run tracking on THIS frame
            t0 = time.time()
            results = model.track(proc, **track_kwargs)

            if results and len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
                r = results[0]
                ids  = r.boxes.id.int().cpu().numpy()
                xyxy = r.boxes.xyxy.cpu().numpy()

                now = time.time()
                for i, box in enumerate(xyxy):
                    x1, y1, x2, y2 = box.astype(int)
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    tid = int(ids[i])

                    direction = lc.update(tid, (cx, cy), now)

                    # ---------- NEW: DB write (+ wrong-way flag) ----------
                    if direction:
                        wrong = (bool(EXPECTED_DIR) and direction != EXPECTED_DIR)
                        _db_insert_event(
                            camera_id=CAMERA_ID,
                            occurred_at=datetime.now(timezone.utc),
                            direction=direction,
                            wrong_way=wrong,
                            track_id=tid,
                            confidence=0.0  # placeholder; use your detector conf if desired
                        )
                    # ------------------------------------------------------

                    if direction == 'A->B':
                        in_count += 1
                    elif direction == 'B->A':
                        out_count += 1

                    if not args.nodraw:
                        cv2.rectangle(proc, (x1, y1), (x2, y2), (0, 200, 0), 2)
                        cv2.putText(proc, f"{tid}", (x1, max(15, y1-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            if not args.nodraw:
                cv2.line(proc, A, B, (0,0,255), 3)
                cv2.putText(proc, f"IN:{in_count} OUT:{out_count} NET:{in_count-out_count}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (50,220,50), 2)
                fps = 1.0 / max(1e-3, (time.time() - t0))
                cv2.putText(proc, f"inferFPS:{fps:.1f}", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow("DOOR COUNTER", proc)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        _db_close()
        print(f"[FINAL] IN={in_count} OUT={out_count} NET={in_count-out_count}")


if __name__ == "__main__":
    main()
