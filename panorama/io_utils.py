"""Image I/O and colour conversion (the only OpenCV use in the pipeline)."""
import glob, os
import cv2
import numpy as np


def load_frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    colour = [cv2.imread(f) for f in files]
    gray = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in colour]
    return files, colour, gray


def save(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))
