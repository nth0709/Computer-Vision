#!/usr/bin/env python3
"""Mark the five hand-picked check points for every adjacent pair (Section 2.3).

    python tools/mark_checkpoints.py data/set1_frames data/checkpoints/set1.json
    python tools/mark_checkpoints.py data/set2_frames data/checkpoints/set2.json

For each pair the two frames are shown side by side. Click a physical spot in the LEFT frame
(frame i), then a magnified view opens: click the exact pixel. Then do the same spot in the RIGHT
frame (frame i+1). Repeat five times, spreading the points over the overlap.
Keys: u = undo the last point, n = next pair (after five points), q = save and quit.
Output: {"0-1": [[x, y, x', y'], ...], ...} in full-resolution frame pixels.
"""
import glob, json, os, sys
import cv2
import numpy as np

ZOOM, HALF = 8, 30


def pick_zoomed(img, x, y, title):
    """Show a (2*HALF)^2 crop magnified ZOOM times; return the clicked full-res coordinate."""
    h, w = img.shape[:2]
    x0, y0 = int(np.clip(x - HALF, 0, w - 2 * HALF)), int(np.clip(y - HALF, 0, h - 2 * HALF))
    crop = cv2.resize(img[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    res = {}

    def cb(ev, cx, cy, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            res["p"] = (x0 + (cx + 0.5) / ZOOM - 0.5, y0 + (cy + 0.5) / ZOOM - 0.5)

    cv2.namedWindow(title); cv2.setMouseCallback(title, cb)
    while "p" not in res:
        cv2.imshow(title, crop)
        if cv2.waitKey(20) == 27:
            break
    cv2.destroyWindow(title)
    return res.get("p")


def main():
    folder, out = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    imgs = [cv2.imread(f) for f in files]
    result = json.load(open(out)) if os.path.exists(out) else {}
    for i in range(len(imgs) - 1):
        key = f"{i}-{i+1}"
        pts = result.get(key, [])
        a, b = imgs[i], imgs[i + 1]
        s = min(1.0, 1800 / (a.shape[1] + b.shape[1]))
        state = {"click": None}

        def cb(ev, cx, cy, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["click"] = (cx / s, cy / s)

        win = f"pair {key}: click LEFT then RIGHT (u undo, n next, q quit)"
        cv2.namedWindow(win); cv2.setMouseCallback(win, cb)
        pending = None
        while True:
            vis = np.hstack([a, b]).copy()
            for k, (x, y, u, v) in enumerate(pts):
                for px, py in ((x, y), (u + a.shape[1], v)):
                    cv2.circle(vis, (int(px), int(py)), 8, (0, 0, 255), 2)
                    cv2.putText(vis, str(k + 1), (int(px) + 10, int(py) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if pending:
                cv2.circle(vis, (int(pending[0]), int(pending[1])), 8, (0, 200, 0), 2)
            cv2.putText(vis, f"{len(pts)}/5 points" + (" - now click the same spot on the RIGHT" if pending else ""),
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.imshow(win, cv2.resize(vis, None, fx=s, fy=s))
            k = cv2.waitKey(20) & 0xFF
            if state["click"] is not None:
                cx, cy = state["click"]; state["click"] = None
                if pending is None and cx < a.shape[1] and len(pts) < 5:
                    pending = pick_zoomed(a, cx, cy, "zoom: left frame")
                elif pending is not None and cx >= a.shape[1]:
                    q = pick_zoomed(b, cx - a.shape[1], cy, "zoom: right frame")
                    if q:
                        pts.append([round(pending[0], 1), round(pending[1], 1), round(q[0], 1), round(q[1], 1)])
                    pending = None
            if k == ord("u"):
                if pending: pending = None
                elif pts: pts.pop()
            if k in (ord("n"), ord("q")) and len(pts) == 5 or k == ord("q"):
                break
        cv2.destroyWindow(win)
        result[key] = pts
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        json.dump(result, open(out, "w"), indent=1)
        print(f"{key}: {len(pts)} points saved to {out}")
        if k == ord("q"):
            break


if __name__ == "__main__":
    main()
