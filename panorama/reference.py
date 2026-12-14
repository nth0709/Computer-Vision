"""Independent reference homographies from OpenCV, used ONLY to cross-check / score our own
results (allowed by Section 2.2). Never used inside the pipeline."""
import cv2
import numpy as np


def reference_homography(g1, g2):
    s = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = s.detectAndCompute(g1, None)
    k2, d2 = s.detectAndCompute(g2, None)
    mm = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in mm if m.distance < 0.7 * n.distance]
    p = np.float32([k1[m.queryIdx].pt for m in good]); q = np.float32([k2[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 1.5, maxIters=20000, confidence=0.9999)
    return H, int(inl.sum()), len(good)
