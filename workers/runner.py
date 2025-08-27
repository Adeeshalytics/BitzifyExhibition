import os, sys, subprocess

mode = os.getenv("MODE","DOOR").upper()
src  = os.getenv("RTSP_URL") or sys.exit("RTSP_URL required")
if mode == "DOOR":
    line = os.getenv("LINE","0.1,0.5,0.9,0.5")
    cmd = ["python","workers/door_counter.py","--src",src,"--line",line]
else:
    roi = os.getenv("ROI","0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9")
    grid= os.getenv("GRID","64,36")
    cmd = ["python","workers/interior_counter.py","--src",src,"--roi",roi,"--grid",grid]
subprocess.call(cmd)
