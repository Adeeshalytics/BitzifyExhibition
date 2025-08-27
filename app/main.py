from fastapi import FastAPI
from pydantic import BaseModel
import psycopg2, os
from typing import List, Optional
from datetime import datetime
from fastapi import Response, HTTPException

DB_DSN = os.getenv("DB_DSN", "dbname=crowd user=crowd password=crowd host=127.0.0.1 port=5432")

app = FastAPI(title="Crowd Monitor API")

def get_conn():
    return psycopg2.connect(DB_DSN)

class LineEvent(BaseModel):
    event_id: int
    camera_id: str
    occurred_at: datetime
    direction: str
    wrong_way: bool
    track_id: Optional[int] = None
    confidence: Optional[float] = None

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/events/line_cross", response_model=List[LineEvent])
def get_line_cross(camera_id: str, limit: int = 50):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT event_id, camera_id, occurred_at, direction, wrong_way, track_id, confidence
            FROM line_cross_events
            WHERE camera_id = %s
            ORDER BY occurred_at DESC
            LIMIT %s
        """, (camera_id, limit))
        rows = cur.fetchall()
    return [LineEvent(
        event_id=r[0], camera_id=r[1], occurred_at=r[2], direction=r[3],
        wrong_way=r[4], track_id=r[5], confidence=r[6]
    ) for r in rows]

@app.get("/counts")
def counts(camera_id: str, limit: int = 60):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT ts, count FROM roi_counts
            WHERE camera_id = %s
            ORDER BY ts DESC
            LIMIT %s
        """, (camera_id, limit))
        rows = cur.fetchall()
    return [{"ts": r[0].isoformat(), "count": r[1]} for r in rows]

@app.get("/heatmap")
def heatmap(camera_id: str, at: str):
    # at = ISO minute timestamp like '2025-08-27T14:20:00Z'
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
          SELECT grid_w, grid_h, encoding, data
          FROM heatmap_tiles
          WHERE camera_id=%s AND ts_minute = %s::timestamptz
        """, (camera_id, at))
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, "No heatmap tile")
    gw, gh, enc, blob = row
    return Response(content=bytes(blob), media_type="image/png")