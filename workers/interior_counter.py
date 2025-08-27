import cv2, time, argparse, numpy as np, os, psycopg2
from ultralytics import YOLO
from shapely.geometry import Point, Polygon
from datetime import datetime, timezone
from dotenv import load_dotenv
load_dotenv()

DB_DSN = os.getenv("DB_DSN", "dbname=crowd user=crowd password=crowd host=127.0.0.1 port=5432")
CAMERA_ID = os.getenv("CAMERA_ID", "interior-1")

def point_in_poly(pt, poly):
    return Polygon(poly).contains(Point(pt))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--roi", default="0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9", help="x1,y1,... normalized")
    ap.add_argument("--grid", default="64,36")
    ap.add_argument("--fps", type=float, default=6.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.src); assert cap.isOpened()
    w, h = int(cap.get(3)), int(cap.get(4))
    vals = list(map(float, args.roi.split(",")))
    roi = [(int(vals[i]*w), int(vals[i+1]*h)) for i in range(0,len(vals),2)]
    gw, gh = map(int, args.grid.split(","))
    grid = np.zeros((gh, gw), dtype=np.float32)
    model = YOLO("yolov8n.pt")
    frame_interval = 1.0/args.fps
    last = 0
    last_minute = None
    conn = psycopg2.connect(DB_DSN); conn.autocommit = True

    while True:
        now = time.time()
        if now - last < frame_interval: time.sleep(0.001); continue
        last = now
        ok, frame = cap.read()
        if not ok: break
        results = model.track(frame, persist=True, classes=[0], verbose=False)
        count = 0
        centers = []

        if results and len(results)>0 and results[0].boxes.id is not None:
            ids = results[0].boxes.id.int().cpu().numpy()
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            for i, box in enumerate(xyxy):
                x1,y1,x2,y2 = box.astype(int)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                if point_in_poly((cx,cy), roi):
                    count += 1
                    centers.append((cx,cy))
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)
        # accumulate heatmap
        for (cx,cy) in centers:
            gx = int(cx / w * gw); gy = int(cy / h * gh)
            if 0 <= gx < gw and 0 <= gy < gh:
                grid[gy,gx] += 1.0

        # draw ROI and count
        cv2.polylines(frame, [np.array(roi,np.int32)], True, (255,0,0), 2)
        cv2.putText(frame, f"COUNT: {count}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (50,220,50), 2)
        cv2.imshow("INTERIOR", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

        # every second, write count snapshot (simple)
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS roi_counts (
                    camera_id TEXT,
                    ts TIMESTAMPTZ,
                    count INT,
                    PRIMARY KEY (camera_id, ts)
                );
            """)
            cur.execute("INSERT INTO roi_counts (camera_id, ts, count) VALUES (%s, now(), %s) ON CONFLICT DO NOTHING;",
                        (CAMERA_ID, count))

        # every minute, flush heatmap to a PNG in DB
        cur_min = datetime.utcnow().replace(second=0, microsecond=0)
        if last_minute is None: last_minute = cur_min
        if cur_min != last_minute:
            arr = grid.copy()
            arr = (arr / (arr.max()+1e-6) * 255).astype(np.uint8)
            ok, buf = cv2.imencode(".png", arr)
            with conn.cursor() as cur:
                cur.execute("""
                CREATE TABLE IF NOT EXISTS heatmap_tiles(
                  camera_id TEXT,
                  ts_minute TIMESTAMPTZ,
                  grid_w INT, grid_h INT, encoding TEXT, data BYTEA,
                  PRIMARY KEY (camera_id, ts_minute)
                );""")
                cur.execute("""INSERT INTO heatmap_tiles (camera_id, ts_minute, grid_w, grid_h, encoding, data)
                               VALUES (%s, %s, %s, %s, 'png', %s)
                               ON CONFLICT DO NOTHING;""",
                            (CAMERA_ID, last_minute, gw, gh, bytes(buf)))
            grid.fill(0.0)
            last_minute = cur_min

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
