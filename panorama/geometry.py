"""Matching, homography estimation (DLT + RANSAC) and chaining, in NumPy."""
import numpy as np


# --------------------------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------------------------
def match_ratio(da, db, ratio=0.75):
    """Nearest neighbour in descriptor space with Lowe's ratio test.

    ratio=None switches the test off (plain nearest neighbour). Returns (K, 2) index pairs.
    """
    if len(da) == 0 or len(db) < 2:
        return np.zeros((0, 2), int)
    da = da.astype(np.float32); db = db.astype(np.float32)
    out_i, out_j = [], []
    bn = (db * db).sum(1)
    for a in range(0, len(da), 2000):
        A = da[a:a + 2000]
        d2 = (A * A).sum(1)[:, None] + bn[None] - 2 * A @ db.T
        d2 = np.maximum(d2, 0)
        nn = np.argpartition(d2, 1, axis=1)[:, :2]
        r = np.arange(len(A))
        d0 = d2[r, nn[:, 0]]; d1 = d2[r, nn[:, 1]]
        swap = d1 < d0
        first = np.where(swap, nn[:, 1], nn[:, 0])
        dd0 = np.minimum(d0, d1); dd1 = np.maximum(d0, d1)
        keep = np.ones(len(A), bool) if ratio is None else np.sqrt(dd0) < ratio * np.sqrt(dd1)
        out_i.append(r[keep] + a); out_j.append(first[keep])
    return np.c_[np.concatenate(out_i), np.concatenate(out_j)].astype(int)


# --------------------------------------------------------------------------------------------
# homography
# --------------------------------------------------------------------------------------------
def normalize_points(p):
    """Hartley normalisation: centroid at 0, mean distance sqrt(2). Returns (p_n, T)."""
    c = p.mean(0)
    d = np.sqrt(((p - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (p - c) * s, T


def dlt(p, q, normalize=True):
    """H with q ~ H p from >= 4 correspondences by solving A h = 0 with the SVD."""
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    if normalize:
        pn, Tp = normalize_points(p)
        qn, Tq = normalize_points(q)
    else:
        pn, qn, Tp, Tq = p, q, np.eye(3), np.eye(3)
    n = len(p)
    A = np.zeros((2 * n, 9))
    x, y = pn[:, 0], pn[:, 1]
    u, v = qn[:, 0], qn[:, 1]
    A[0::2, 0] = x; A[0::2, 1] = y; A[0::2, 2] = 1
    A[0::2, 6] = -u * x; A[0::2, 7] = -u * y; A[0::2, 8] = -u
    A[1::2, 3] = x; A[1::2, 4] = y; A[1::2, 5] = 1
    A[1::2, 6] = -v * x; A[1::2, 7] = -v * y; A[1::2, 8] = -v
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tq) @ Hn @ Tp
    return H / H[2, 2] if abs(H[2, 2]) > 1e-15 else H


def apply_h(H, p):
    p = np.asarray(p, np.float64)
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def transfer_error(H, p, q):
    return np.linalg.norm(apply_h(H, p) - q, axis=1)


def ransac_iterations_needed(w, p=0.99, n=4):
    """N = log(1 - p) / log(1 - w^n)."""
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** n)))


def ransac_homography(p, q, n_iter=500, tau=3.0, normalize=True, refit=True, rng=None):
    """RANSAC as in the lecture: repeat n_iter times {pick 4 random matches, DLT, count the
    matches whose transfer error is below tau}; keep the H with the most inliers.

    refit=True re-estimates H from all inliers of the best sample (twice, re-collecting the
    inliers), because the best 4-point sample is not the best homography. Returns a dict.
    """
    rng = np.random.default_rng(rng)
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    n = len(p)
    res = dict(H=None, H4=None, inliers=np.zeros(n, bool), iterations=0, sample=None)
    if n < 4:
        return res
    best_cnt, best = -1, None
    for it in range(n_iter):
        idx = rng.choice(n, 4, replace=False)
        H = dlt(p[idx], q[idx], normalize)
        # an H with no inverse (e.g. three of the four points on one line) cannot be chained
        if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-8:
            continue
        inl = transfer_error(H, p, q) < tau
        c = inl.sum()
        if c > best_cnt:
            best_cnt, best = c, (H, inl, idx)
    res["iterations"] = n_iter
    if best is None:
        return res
    H4, inl, idx = best
    res.update(H4=H4, sample=idx)
    H = H4
    if refit and inl.sum() >= 4:
        for _ in range(2):
            H = dlt(p[inl], q[inl], normalize)
            inl = transfer_error(H, p, q) < tau
    res.update(H=H, inliers=inl)
    return res


# --------------------------------------------------------------------------------------------
# chaining
# --------------------------------------------------------------------------------------------
def chain_to_reference(pair_H, ref):
    """pair_H[i] maps frame i to frame i+1. Returns T[i] mapping frame i into frame `ref`."""
    n = len(pair_H) + 1
    T = [None] * n
    T[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):          # i -> i+1 -> ... -> ref
        T[i] = T[i + 1] @ pair_H[i]
    for i in range(ref + 1, n):               # i -> i-1 -> ... -> ref
        T[i] = T[i - 1] @ np.linalg.inv(pair_H[i - 1])
    return [t / t[2, 2] for t in T]
