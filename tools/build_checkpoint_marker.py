#!/usr/bin/env python3
"""Build a self-contained browser tool for marking check points (no install needed).

    python tools/build_checkpoint_marker.py            # -> checkpoint_marker.html
Open the HTML file in a browser, mark five points per pair, save set1.json / set2.json and put
them in data/checkpoints/. The frames of data/set1_frames and data/set2_frames are embedded.
"""
import base64, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "checkpoint_marker.html")
frames = {s: ["data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode()
              for f in sorted(glob.glob(os.path.join(ROOT, "data", f"{s}_frames", "frame_*.jpg")))]
          for s in ("set1", "set2")}
tpl = open(os.path.join(ROOT, "tools", "checkpoint_marker_template.html"), encoding="utf-8").read()
open(out, "w", encoding="utf-8").write(tpl.replace("__FRAMES__", json.dumps(frames)))
print("written", out)
