"""Key-point detection (Harris, SIFT/DoG) and the SIFT descriptor, written in NumPy.

All options of the SIFT detector and descriptor live in one config dict so that E1b can switch
each improvement on and off independently. LECTURE_CFG is the descriptor exactly as in the
lecture; FINAL_CFG is the version kept after E1b.
"""
import numpy as np
from .imgproc import (gaussian_blur, gradients, downsample2, upsample2, bilinear, nearest,
                      max_filter3, min_filter3, max_filter)

# --------------------------------------------------------------------------------------------
# configurations
# --------------------------------------------------------------------------------------------
LECTURE_CFG = dict(
    s=3,                  # intervals per octave
    sigma0=1.6,           # base blur of each octave
    n_octaves=None,       # None: as many as fit (at least 2, at most 5)
    contrast=0.010,       # |DoG| threshold on images scaled to [0, 1]
    # --- improvements studied in E1b (all off = lecture version) ---
    interp_sample=False,  # I1 bilinear sampling of gradients inside the rotated window
    win_scale=False,      # I2 window size proportional to the key-point sigma (cell = 3 sigma)
    gauss_weight=False,   # I3 Gaussian weighting of the window (sigma = half the window)
    trilinear=False,      # I4 soft (trilinear) binning in x, y and orientation
    clip=False,           # I5 clip at 0.2 and renormalise
    ori_refine=False,     # I6 smoothed 36-bin histogram, parabolic peak, extra peaks >= 80 %
    refine=False,         # I7 sub-pixel/sub-scale localisation (Taylor) + edge rejection r = 10
    upsample=False,       # I8 double the input image before the first octave
)

IMPROVEMENTS = [
    ("interp_sample", "I1 bilinear gradient sampling"),
    ("win_scale", "I2 window scaled with sigma"),
    ("gauss_weight", "I3 Gaussian window weight"),
    ("trilinear", "I4 trilinear binning"),
    ("clip", "I5 clip 0.2 + renormalise"),
    ("ori_refine", "I6 orientation refinement"),
    ("refine", "I7 Taylor localisation + edge test"),
    ("upsample", "I8 doubled input image"),
]


def make_cfg(**kw):
    c = dict(LECTURE_CFG)
    c.update(kw)
    return c


# FINAL_CFG is set from the E1b results (see experiments/e1b.py and the report):
# improvements that raised correct matches were kept, the others left out.
FINAL_CFG = make_cfg(win_scale=True, interp_sample=True, trilinear=True, ori_refine=True, clip=True,
                     upsample=True)


def to_float_gray(gray):
    g = np.asarray(gray, dtype=np.float32)
    return g / 255.0 if g.max() > 1.5 else g


# --------------------------------------------------------------------------------------------
# Harris (fixed scale)
# --------------------------------------------------------------------------------------------
def harris(gray, sigma_d=1.0, sigma_i=2.0, k=0.04, nms_radius=3, rel_thresh=0.001, max_kp=2000,
           border=8):
    """Harris corners at one fixed scale. Returns (N, 2) positions (x, y) and the response map."""
    img = to_float_gray(gray)
    gx, gy = gradients(gaussian_blur(img, sigma_d))
    sxx = gaussian_blur(gx * gx, sigma_i)
    syy = gaussian_blur(gy * gy, sigma_i)
    sxy = gaussian_blur(gx * gy, sigma_i)
    R = sxx * syy - sxy * sxy - k * (sxx + syy) ** 2
    peak = (R == max_filter(R, nms_radius)) & (R > rel_thresh * R.max())
    peak[:border] = peak[-border:] = False
    peak[:, :border] = peak[:, -border:] = False
    ys, xs = np.nonzero(peak)
    order = np.argsort(-R[ys, xs])[:max_kp]
    return np.c_[xs[order], ys[order]].astype(np.float64), R


def harris_features(gray, cfg=None, max_kp=2000):
    """Harris corners + the SIFT descriptor at a fixed scale (sigma = 1.6, octave 0)."""
    cfg = cfg or FINAL_CFG
    img = to_float_gray(gray)
    xy, _ = harris(img, max_kp=max_kp)
    G = gaussian_blur(img, np.sqrt(cfg["sigma0"] ** 2 - 0.5 ** 2))
    gx, gy = gradients(G)
    sig = np.full(len(xy), cfg["sigma0"])
    xs, ys, sg, th, desc = _orient_and_describe(gx, gy, xy[:, 0], xy[:, 1], sig, cfg)
    kp = np.c_[xs, ys, sg, th]
    return kp, desc


# --------------------------------------------------------------------------------------------
# SIFT detector
# --------------------------------------------------------------------------------------------
def build_pyramid(img, cfg):
    s, sigma0 = cfg["s"], cfg["sigma0"]
    if cfg["upsample"]:
        base = upsample2(img)
        cur = 1.0                 # the doubled image carries blur 2 x 0.5
    else:
        base = img
        cur = 0.5
    base = gaussian_blur(base, np.sqrt(max(sigma0 ** 2 - cur ** 2, 0.01)))
    n_oct = cfg["n_octaves"]
    if n_oct is None:
        n_oct = int(np.clip(np.floor(np.log2(min(base.shape))) - 4, 2, 5))
    kf = 2.0 ** (1.0 / s)
    gauss, dog = [], []
    for o in range(n_oct):
        layers = [base]
        for i in range(1, s + 3):
            sig_prev = sigma0 * kf ** (i - 1)
            sig_new = sigma0 * kf ** i
            layers.append(gaussian_blur(layers[-1], np.sqrt(sig_new ** 2 - sig_prev ** 2)))
        gauss.append(np.stack(layers))
        dog.append(np.stack([layers[i + 1] - layers[i] for i in range(s + 2)]))
        base = downsample2(layers[s])        # blur 2 sigma0 -> sigma0 after halving
        if min(base.shape) < 16:
            break
    return gauss, dog


def _find_extrema(D, thr, border=5):
    """26-neighbour extrema of a DoG stack (L, h, w) in layers 1..L-2."""
    L, h, w = D.shape
    mx = np.stack([max_filter3(D[l]) for l in range(L)])
    mn = np.stack([min_filter3(D[l]) for l in range(L)])
    out = []
    for l in range(1, L - 1):
        c = D[l]
        is_max = (c >= mx[l - 1]) & (c >= mx[l]) & (c >= mx[l + 1]) & (c > thr)
        is_min = (c <= mn[l - 1]) & (c <= mn[l]) & (c <= mn[l + 1]) & (c < -thr)
        m = is_max | is_min
        m[:border] = m[-border:] = False
        m[:, :border] = m[:, -border:] = False
        ys, xs = np.nonzero(m)
        out.append(np.c_[np.full(len(xs), l), ys, xs])
    return np.concatenate(out) if out else np.zeros((0, 3), int)


def _refine(D, pts, thr, edge_r=10.0, max_iter=5, border=5):
    """Taylor-expansion localisation (Lowe 2004, Sec. 4) and the edge test (Sec. 4.1)."""
    L, h, w = D.shape
    keep = []
    for l, y, x in pts:
        ok = False
        for _ in range(max_iter):
            if not (1 <= l <= L - 2 and border <= y < h - border and border <= x < w - border):
                break
            c = D[l, y, x]
            g = 0.5 * np.array([D[l, y, x + 1] - D[l, y, x - 1],
                                D[l, y + 1, x] - D[l, y - 1, x],
                                D[l + 1, y, x] - D[l - 1, y, x]])
            dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * c
            dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * c
            dss = D[l + 1, y, x] + D[l - 1, y, x] - 2 * c
            dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
            dxs = 0.25 * (D[l + 1, y, x + 1] - D[l + 1, y, x - 1] - D[l - 1, y, x + 1] + D[l - 1, y, x - 1])
            dys = 0.25 * (D[l + 1, y + 1, x] - D[l + 1, y - 1, x] - D[l - 1, y + 1, x] + D[l - 1, y - 1, x])
            Hm = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
            try:
                off = -np.linalg.solve(Hm, g)
            except np.linalg.LinAlgError:
                break
            if np.all(np.abs(off) < 0.5):
                ok = True
                break
            x += int(np.rint(off[0])); y += int(np.rint(off[1])); l += int(np.rint(off[2]))
        if not ok:
            continue
        val = c + 0.5 * g.dot(off)
        if abs(val) < thr:
            continue
        tr, det = dxx + dyy, dxx * dyy - dxy * dxy
        if det <= 0 or tr * tr * edge_r >= (edge_r + 1) ** 2 * det:
            continue
        keep.append((l + off[2], y + off[1], x + off[0], l, y, x))
    return np.array(keep, dtype=np.float64).reshape(-1, 6)


def sift_features(gray, cfg=None):
    """Detect DoG key-points and describe them.

    Returns kp (N, 4) = [x, y, sigma, theta] in input-image pixels/radians and desc (N, 128).
    """
    cfg = cfg or FINAL_CFG
    img = to_float_gray(gray)
    gauss, dog = build_pyramid(img, cfg)
    s, sigma0 = cfg["s"], cfg["sigma0"]
    up = 2.0 if cfg["upsample"] else 1.0
    all_kp, all_desc = [], []
    for o, (G, D) in enumerate(zip(gauss, dog)):
        pts = _find_extrema(D, 0.5 * cfg["contrast"] if cfg["refine"] else cfg["contrast"])
        if cfg["refine"]:
            r = _refine(D, pts.astype(int), cfg["contrast"])
            lf, yf, xf, li = r[:, 0], r[:, 1], r[:, 2], r[:, 3].astype(int)
        else:
            lf, yf, xf = pts[:, 0].astype(float), pts[:, 1].astype(float), pts[:, 2].astype(float)
            li = pts[:, 0].astype(int)
        if len(lf) == 0:
            continue
        sig_oct = sigma0 * 2.0 ** (lf / s)
        for l in np.unique(li):
            sel = li == l
            gx, gy = gradients(G[l])
            xs, ys, sg, th, desc = _orient_and_describe(gx, gy, xf[sel], yf[sel], sig_oct[sel], cfg)
            # downsample2 keeps pixels 0, 2, 4, ...: x_base = 2^o x_oct; the doubled image maps
            # back with x_in = (x_up + 0.5) / 2 - 0.5 (pixel centres at integer coordinates)
            xb, yb = 2.0 ** o * xs, 2.0 ** o * ys
            if up == 2.0:
                xb, yb = (xb + 0.5) / 2 - 0.5, (yb + 0.5) / 2 - 0.5
            all_kp.append(np.c_[xb, yb, sg * 2.0 ** o / up, th])
            all_desc.append(desc)
    if not all_kp:
        return np.zeros((0, 4)), np.zeros((0, 128), np.float32)
    return np.concatenate(all_kp), np.concatenate(all_desc)


# --------------------------------------------------------------------------------------------
# orientation + descriptor
# --------------------------------------------------------------------------------------------
def _orientations(gx, gy, xs, ys, sig, cfg):
    """Dominant orientation(s) from a 36-bin histogram. Returns (index into input, theta)."""
    h, w = gx.shape
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    sw = 1.5 * sig                                  # Gaussian weight sigma
    rad = np.ceil(3 * sw).astype(int)
    R = int(rad.max())
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    ox = ox.ravel(); oy = oy.ravel()
    cx = np.rint(xs).astype(int); cy = np.rint(ys).astype(int)
    px = cx[:, None] + ox[None]; py = cy[:, None] + oy[None]
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h) & \
             (np.abs(ox)[None] <= rad[:, None]) & (np.abs(oy)[None] <= rad[:, None])
    pxc = np.clip(px, 0, w - 1); pyc = np.clip(py, 0, h - 1)
    dx = px - xs[:, None]; dy = py - ys[:, None]
    wgt = np.exp(-(dx ** 2 + dy ** 2) / (2 * sw[:, None] ** 2)) * mag[pyc, pxc] * inside
    b = np.floor((ang[pyc, pxc] + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    hist = np.zeros((len(xs), 36))
    np.add.at(hist, (np.repeat(np.arange(len(xs)), px.shape[1]), b.ravel()), wgt.ravel())
    idx, th = [], []
    if not cfg["ori_refine"]:
        best = hist.argmax(1)
        th = (best + 0.5) / 36 * 2 * np.pi - np.pi
        return np.arange(len(xs)), th
    for _ in range(2):                              # smoothing as in OpenCV / Lowe's code
        hist = (np.roll(hist, 1, 1) + hist * 2 + np.roll(hist, -1, 1)) / 4
    left = np.roll(hist, 1, 1); right = np.roll(hist, -1, 1)
    peaks = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(1, keepdims=True))
    ki, bi = np.nonzero(peaks)
    l, c, r = left[ki, bi], hist[ki, bi], right[ki, bi]
    off = 0.5 * (l - r) / (l - 2 * c + r + 1e-12)
    th = (bi + 0.5 + off) / 36 * 2 * np.pi - np.pi
    return ki, th


def _orient_and_describe(gx, gy, xs, ys, sig, cfg):
    ki, th = _orientations(gx, gy, xs, ys, sig, cfg)
    xs, ys, sig = xs[ki], ys[ki], sig[ki]
    desc = _describe(gx, gy, xs, ys, sig, th, cfg)
    return xs, ys, sig, th, desc


def _describe(gx, gy, xs, ys, sig, th, cfg, chunk=1500):
    out = []
    for a in range(0, len(xs), chunk):
        b = slice(a, a + chunk)
        out.append(_describe_chunk(gx, gy, xs[b], ys[b], sig[b], th[b], cfg))
    return np.concatenate(out) if out else np.zeros((0, 128), np.float32)


def _describe_chunk(gx, gy, xs, ys, sig, th, cfg):
    K = len(xs)
    g = (np.arange(16) - 7.5)                          # sample offsets in window units
    V, U = np.meshgrid(g, g, indexing="ij")            # V: rows (down), U: columns (right)
    U = U.ravel(); V = V.ravel()
    spacing = 0.75 * sig if cfg["win_scale"] else np.ones(K)   # Lowe: cell = 3 sigma = 4 samples
    c, s = np.cos(th), np.sin(th)
    du = U[None] * spacing[:, None]; dv = V[None] * spacing[:, None]
    px = xs[:, None] + c[:, None] * du - s[:, None] * dv
    py = ys[:, None] + s[:, None] * du + c[:, None] * dv
    if cfg["interp_sample"]:
        sx = bilinear(gx, px, py, fill=0.0); sy = bilinear(gy, px, py, fill=0.0)
    else:
        sx = nearest(gx, px, py, fill=0.0); sy = nearest(gy, px, py, fill=0.0)
    mag = np.hypot(sx, sy)
    rel = (np.arctan2(sy, sx) - th[:, None]) % (2 * np.pi)
    if cfg["gauss_weight"]:
        mag = mag * np.exp(-(U ** 2 + V ** 2) / (2 * 8.0 ** 2))[None]
    hist = np.zeros((K, 4, 4, 8), np.float64)
    kidx = np.repeat(np.arange(K), 256)
    if cfg["trilinear"]:
        cu = (U + 8) / 4 - 0.5; cv = (V + 8) / 4 - 0.5           # continuous cell coordinates
        co = rel * 8 / (2 * np.pi)
        u0 = np.floor(cu).astype(int); v0 = np.floor(cv).astype(int)
        fu = cu - u0; fv = cv - v0
        o0 = np.floor(co).astype(int); fo = co - o0
        for dv_, wv in ((0, 1 - fv), (1, fv)):
            for du_, wu in ((0, 1 - fu), (1, fu)):
                vv = v0 + dv_; uu = u0 + du_
                okc = (vv >= 0) & (vv < 4) & (uu >= 0) & (uu < 4)
                for do_, wo in ((0, 1 - fo), (1, fo)):
                    oo = (o0 + do_) % 8
                    wt = mag * (wv * wu * okc)[None] * wo
                    np.add.at(hist, (kidx, np.tile(np.clip(vv, 0, 3), K), np.tile(np.clip(uu, 0, 3), K),
                                     oo.ravel()), wt.ravel())
    else:
        cell_v = (np.arange(256) // 16) // 4
        cell_u = (np.arange(256) % 16) // 4
        ob = np.floor(rel * 8 / (2 * np.pi)).astype(int) % 8
        np.add.at(hist, (kidx, np.tile(cell_v, K), np.tile(cell_u, K), ob.ravel()), mag.ravel())
    d = hist.reshape(K, 128)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    if cfg["clip"]:
        d = np.minimum(d, 0.2)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return d.astype(np.float32)
