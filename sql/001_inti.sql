CREATE TABLE IF NOT EXISTS cameras (
  camera_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  rtsp_url TEXT NOT NULL,
  mode TEXT CHECK (mode IN ('DOOR','INTERIOR')) NOT NULL,
  expected_dir TEXT NULL
);

CREATE TABLE IF NOT EXISTS line_cross_events (
  event_id BIGSERIAL PRIMARY KEY,
  camera_id TEXT REFERENCES cameras(camera_id),
  occurred_at TIMESTAMPTZ NOT NULL,
  direction TEXT CHECK (direction IN ('A->B','B->A')) NOT NULL,
  wrong_way BOOLEAN DEFAULT FALSE,
  track_id BIGINT,
  confidence REAL
);

CREATE INDEX IF NOT EXISTS idx_lc_cam_time ON line_cross_events (camera_id, occurred_at DESC);

-- seed one camera (edit rtsp_url to yours)
INSERT INTO cameras (camera_id, name, rtsp_url, mode, expected_dir)
VALUES ('entrance-1', 'Main Entrance', 'rtsp://USER:PASS@CAM_IP/stream1', 'DOOR', 'A->B')
ON CONFLICT (camera_id) DO NOTHING;
