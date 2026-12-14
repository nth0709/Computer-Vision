"""The full pipeline as one function per step, plus a small feature cache."""
import hashlib, json, os
import numpy as np
from .features import sift_features, harris_features, FINAL_CFG
from .geometry import match_ratio, ransac_homography, chain_to_reference
from .compose import stitch

# settings chosen from the experiments (see report, Section 5)
DEFAULTS = dict(detector="sift", ratio=0.75, tau=10.0, ransac_iter=500, refit=True, normalize=True,
                reference="middle", band=50, warp="bilinear")

CACHE = os.path.join(os.path.dirname(__file__), "..", "cache")


def detect_and_describe(gray, detector="sift", cfg=None, cache_key=None):
    """Step 1+2: key-points (N, 4: x, y, sigma, theta) and descriptors (N, 128)."""
    cfg = cfg or FINAL_CFG
    path = None
    if cache_key is not None:
        h = hashlib.md5(json.dumps([cache_key, detector, sorted(cfg.items())], default=str).encode()).hexdigest()[:16]
        path = os.path.join(CACHE, h + ".npz")
        if os.path.exists(path):
            z = np.load(path)
            return z["kp"], z["desc"]
    if detector == "sift":
        kp, desc = sift_features(gray, cfg)
    else:
        kp, desc = harris_features(gray, cfg)
    if path is not None:
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, kp=kp, desc=desc)
    return kp, desc


def match(fa, fb, ratio=0.75):
    """Step 3: ratio-test matches -> (p, q, index pairs)."""
    m = match_ratio(fa[1], fb[1], ratio)
    return fa[0][m[:, 0], :2], fb[0][m[:, 1], :2], m


def estimate_pair(p, q, tau=10.0, n_iter=500, refit=True, normalize=True, rng=0):
    """Step 4: homography mapping frame i to frame i+1 (DLT inside RANSAC)."""
    return ransac_homography(p, q, n_iter=n_iter, tau=tau, refit=refit, normalize=normalize, rng=rng)


def run_pipeline(grays, colours, keys=None, **over):
    """Pairwise homographies -> chaining -> warping -> blending. Returns a dict of everything."""
    o = dict(DEFAULTS); o.update(over)
    keys = keys or [None] * len(grays)
    feats = [detect_and_describe(g, o["detector"], o.get("cfg"), k) for g, k in zip(grays, keys)]
    pairs = []
    for i in range(len(grays) - 1):
        p, q, m = match(feats[i], feats[i + 1], o["ratio"])
        r = estimate_pair(p, q, o["tau"], o["ransac_iter"], o["refit"], o["normalize"], rng=i)
        r.update(p=p, q=q, matches=m)
        pairs.append(r)
    Hs = [r["H"] for r in pairs]
    ref = (len(grays) - 1) // 2 if o["reference"] == "middle" else (0 if o["reference"] == "first" else int(o["reference"]))
    Ts = chain_to_reference(Hs, ref)
    out = dict(feats=feats, pairs=pairs, Ts=Ts, ref=ref, opts=o)
    if o.get("compose", True):
        I, M, Tc, canvas, parts, bstats = stitch(colours, Ts, o["band"], o["warp"], return_parts=True)
        out.update(pano=I, mask=M, Tc=Tc, canvas=canvas, parts=parts, blend_stats=bstats)
    return out
