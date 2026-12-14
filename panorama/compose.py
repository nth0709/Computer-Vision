"""Warping (inverse and forward) and alpha blending, in NumPy."""
import numpy as np
from .imgproc import bilinear, nearest
from .geometry import apply_h


def canvas_from_transforms(Ts, shapes):
    """Translate so every warped frame lands at non-negative coordinates.

    Ts[i] maps frame i into the reference frame. Returns (Ts_on_canvas, (H, W)).
    """
    corners = []
    for T, (h, w) in zip(Ts, shapes):
        c = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
        corners.append(apply_h(T, c))
    c = np.concatenate(corners)
    x0, y0 = np.floor(c.min(0)).astype(int)
    x1, y1 = np.ceil(c.max(0)).astype(int)
    Tr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return [Tr @ T for T in Ts], (int(y1 - y0), int(x1 - x0))


def _bbox(T, shape, canvas):
    h, w = shape
    c = apply_h(T, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float))
    x0 = max(0, int(np.floor(c[:, 0].min()))); x1 = min(canvas[1], int(np.ceil(c[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(c[:, 1].min()))); y1 = min(canvas[0], int(np.ceil(c[:, 1].max())) + 1)
    return x0, x1, y0, y1


def inverse_warp(img, T, canvas, method="bilinear"):
    """For each canvas pixel q, sample img at T^-1 q. Returns (warped float32, mask)."""
    Hc, Wc = canvas
    C = img.shape[2] if img.ndim == 3 else 1
    out = np.zeros((Hc, Wc, C), np.float32)
    mask = np.zeros((Hc, Wc), bool)
    x0, x1, y0, y1 = _bbox(T, img.shape[:2], canvas)
    if x1 <= x0 or y1 <= y0:
        return out, mask
    Ti = np.linalg.inv(T)
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    den = Ti[2, 0] * X + Ti[2, 1] * Y + Ti[2, 2]
    sx = (Ti[0, 0] * X + Ti[0, 1] * Y + Ti[0, 2]) / den
    sy = (Ti[1, 0] * X + Ti[1, 1] * Y + Ti[1, 2]) / den
    h, w = img.shape[:2]
    m = (sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5)
    src = img.reshape(h, w, C).astype(np.float32)
    if method == "bilinear":
        v = bilinear(src, sx, sy, fill=None)
    else:
        v = nearest(src, sx, sy, fill=0.0)
    out[y0:y1, x0:x1] = np.where(m[..., None], v, 0)
    mask[y0:y1, x0:x1] = m
    return out, mask


def footprint(T, shape, canvas):
    """Canvas pixels whose pre-image lies inside the source frame."""
    h, w = shape
    _, m = inverse_warp(np.zeros((h, w), np.float32), T, canvas, "nearest")
    return m


def forward_warp(img, T, canvas, method="nearest"):
    """Push each source pixel p to T p. 'nearest' rounds; 'bilinear' splats into 4 neighbours.

    Returns (warped, written_mask, holes) where holes are footprint pixels that got nothing.
    """
    Hc, Wc = canvas
    h, w = img.shape[:2]
    C = img.shape[2] if img.ndim == 3 else 1
    src = img.reshape(h, w, C).astype(np.float32).reshape(-1, C)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    q = apply_h(T, np.c_[X.ravel(), Y.ravel()])
    acc = np.zeros((Hc * Wc, C), np.float64)
    wsum = np.zeros(Hc * Wc, np.float64)
    if method == "nearest":
        xi = np.rint(q[:, 0]).astype(int); yi = np.rint(q[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < Wc) & (yi >= 0) & (yi < Hc)
        lin = yi[ok] * Wc + xi[ok]
        for c in range(C):
            acc[lin, c] = src[ok, c]                 # last write wins
        wsum[lin] = 1
    else:
        x0 = np.floor(q[:, 0]).astype(int); y0 = np.floor(q[:, 1]).astype(int)
        fx = q[:, 0] - x0; fy = q[:, 1] - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                xi = x0 + dx; yi = y0 + dy
                ok = (xi >= 0) & (xi < Wc) & (yi >= 0) & (yi < Hc)
                lin = yi[ok] * Wc + xi[ok]
                wt = (wx * wy)[ok]
                np.add.at(wsum, lin, wt)
                for c in range(C):
                    np.add.at(acc[:, c], lin, wt * src[ok, c])
    written = wsum > 1e-6
    out = np.zeros_like(acc)
    out[written] = acc[written] / wsum[written, None]
    out = out.reshape(Hc, Wc, C).astype(np.float32)
    written = written.reshape(Hc, Wc)
    fp = footprint(T, (h, w), canvas)
    holes = fp & ~written
    return out, written & fp, holes


# --------------------------------------------------------------------------------------------
# blending
# --------------------------------------------------------------------------------------------
def alpha_for_overlap(ov, band):
    """alpha of the LEFT image over the overlap mask `ov`, row by row.

    band: 0 (hard seam at the middle), a width in px (linear ramp centred at the middle of the
    overlap), or 'full' (ramp from 1 to 0 across the whole overlap, as in class).
    Returns (alpha (H, W) float, seam column per row or -1).
    """
    H, W = ov.shape
    alpha = np.zeros((H, W), np.float32)
    seam = np.full(H, -1.0)
    rows = np.nonzero(ov.any(1))[0]
    xs = np.arange(W, dtype=np.float32)
    for y in rows:
        cols = np.nonzero(ov[y])[0]
        a0, a1 = cols[0], cols[-1]
        m = 0.5 * (a0 + a1)
        seam[y] = m
        if band == "full":
            a = np.clip((a1 - xs) / max(a1 - a0, 1), 0, 1)
        elif band == 0:
            a = (xs < m).astype(np.float32)
        else:
            a = np.clip(0.5 - (xs - m) / band, 0, 1)
        alpha[y] = a * ov[y]
    return alpha, seam


def blend_pair(I1, m1, I2, m2, band, stats=None):
    """Blend two warped images. I1 must be the left one. Returns (I, mask)."""
    ov = m1 & m2
    alpha, seam = alpha_for_overlap(ov, band)
    out = np.where(m1[..., None], I1, 0) + np.where((m2 & ~m1)[..., None], I2, 0)
    a = alpha[..., None]
    out = np.where(ov[..., None], a * I1 + (1 - a) * I2, out)
    if stats is not None and ov.any():
        g1 = I1.mean(2); g2 = I2.mean(2); gc = out.mean(2)
        diff = np.abs(g1 - g2)
        stats["ghost"] = float((4 * alpha * (1 - alpha) * diff)[ov].mean())
        # seam visibility: horizontal gradient of the result at the seam, in excess of what
        # the two inputs have there on their own
        gx = lambda g: np.abs(np.diff(g, axis=1, append=g[:, -1:]))
        ex = []
        for y in np.nonzero(seam >= 0)[0]:
            x = int(round(seam[y]))
            sl = slice(max(0, x - 3), x + 4)
            ex.append(gx(gc[y:y + 1])[0, sl].mean() - 0.5 * (gx(g1[y:y + 1])[0, sl].mean() + gx(g2[y:y + 1])[0, sl].mean()))
        stats["seam_excess_grad"] = float(np.mean(ex))
        stats["overlap_mean_absdiff"] = float(diff[ov].mean())
        stats["overlap_px"] = int(ov.sum())
    return out, m1 | m2


def stitch(images, Ts, band=50, warp_method="bilinear", return_parts=False):
    """Warp every frame into the reference frame (inverse warping) and blend left to right."""
    shapes = [im.shape[:2] for im in images]
    Tc, canvas = canvas_from_transforms(Ts, shapes)
    parts = [inverse_warp(im, T, canvas, warp_method) for im, T in zip(images, Tc)]
    cx = [np.nonzero(m.any(0))[0].mean() for _, m in parts]
    order = np.argsort(cx)
    I, M = parts[order[0]]
    stats = []
    for k in order[1:]:
        st = {}
        I, M = blend_pair(I, M, parts[k][0], parts[k][1], band, st)
        stats.append(st)
    if return_parts:
        return I, M, Tc, canvas, parts, stats
    return I, M, stats
