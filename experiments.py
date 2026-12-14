"""Experiments E1a-E9 and the final panoramas. Called from run.py, one function per flag."""
import csv, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2   # drawing / I/O only

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from panorama.io_utils import load_frames, save
from panorama.features import (sift_features, harris_features, make_cfg, FINAL_CFG, LECTURE_CFG,
                               IMPROVEMENTS)
from panorama.geometry import (match_ratio, ransac_homography, dlt, transfer_error, apply_h,
                               chain_to_reference, ransac_iterations_needed, normalize_points)
from panorama.compose import (canvas_from_transforms, inverse_warp, forward_warp, stitch, footprint)
from panorama.pipeline import detect_and_describe, match, estimate_pair, run_pipeline, DEFAULTS
from panorama.reference import reference_homography
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
from matplotlib import font_manager as _fm
_have = {f.name for f in _fm.fontManager.ttflist}
_kfont = next((n for n in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR") if n in _have), "DejaVu Sans")
plt.rcParams.update({"font.family": _kfont, "axes.unicode_minus": False, "font.size": 9, "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, C4, C5 = "#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#b23a48"

_frames = {}


def frames(name):
    if name not in _frames:
        _frames[name] = load_frames(os.path.join(DATA, name))
    return _frames[name]


def out_dir(exp):
    d = os.path.join(RES, exp)
    os.makedirs(d, exist_ok=True)
    return d


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, float):
        return None if not np.isfinite(o) else round(o, 5)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def save_stats(exp, stats, rows=None):
    d = out_dir(exp)
    with open(os.path.join(d, "stats.json"), "w") as f:
        json.dump(jsonable(stats), f, indent=1)
    if rows:
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(d, "stats.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(jsonable(r))


def feats(setname, i, detector="sift", cfg=None):
    f, c, g = frames(setname)
    return detect_and_describe(g[i], detector, cfg or FINAL_CFG, cache_key=os.path.relpath(f[i], ROOT))


_ref = {}


def ref_H(setname, i, j):
    """OpenCV reference homography i -> j (cross-check only)."""
    k = (setname, i, j)
    if k not in _ref:
        g = frames(setname)[2]
        _ref[k] = reference_homography(g[i], g[j])
    return _ref[k]


# --------------------------------------------------------------------------------------------
# check points
# --------------------------------------------------------------------------------------------
def checkpoints(setname):
    """Hand-marked check points (data/checkpoints/<set>.json). If the file does not exist yet,
    PROVISIONAL points are made from the OpenCV reference homography and flagged as such."""
    path = os.path.join(DATA, "checkpoints", setname.split("_")[0] + ".json")
    n = len(frames(setname)[0])
    if os.path.exists(path):
        with open(path) as f:
            cp = json.load(f)
        return {k: np.array(v, float) for k, v in cp.items()}, False
    cp = {}
    h, w = frames(setname)[2][0].shape
    for i in range(n - 1):
        H = ref_H(setname, i, i + 1)[0]
        # five points spread over the part of frame i that lands inside frame i+1
        X, Y = np.meshgrid(np.linspace(20, w - 20, 60), np.linspace(20, h - 20, 34))
        P = np.c_[X.ravel(), Y.ravel()]
        Q = apply_h(H, P)
        inside = (Q[:, 0] > 20) & (Q[:, 0] < w - 20) & (Q[:, 1] > 20) & (Q[:, 1] < h - 20)
        P = P[inside]
        x0, x1 = P[:, 0].min(), P[:, 0].max()
        want = [(0.15, 0.2), (0.85, 0.2), (0.5, 0.5), (0.15, 0.8), (0.85, 0.8)]
        pts = []
        for fx, fy in want:
            t = np.array([x0 + fx * (x1 - x0), 20 + fy * (h - 40)])
            p = P[np.argmin(((P - t) ** 2).sum(1))]
            pts.append(np.r_[p, apply_h(H, p[None])[0]])
        cp[f"{i}-{i + 1}"] = np.array(pts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path.replace(".json", "_PROVISIONAL.json"), "w") as f:
        json.dump(jsonable(cp), f, indent=1)
    return cp, True


def cp_error(H, pts):
    if H is None:
        return np.nan
    return float(transfer_error(H, pts[:, :2], pts[:, 2:]).mean())


# --------------------------------------------------------------------------------------------
# final panoramas
# --------------------------------------------------------------------------------------------
def panorama():
    d = out_dir("panorama")
    stats = {}
    for setname, tag in [("set1_frames", "set1"), ("set1_every30", "set1_every30"),
                         ("set2_frames", "set2"), ("set2_every30", "set2_every30")]:
        f, c, g = frames(setname)
        keys = [os.path.relpath(x, ROOT) for x in f]
        r = run_pipeline(g, c, keys=keys)
        save(os.path.join(d, f"{tag}_panorama.jpg"), r["pano"])
        stats[tag] = dict(frames=len(f), canvas=r["canvas"], reference=r["ref"],
                          matches=[len(p["p"]) for p in r["pairs"]],
                          inliers=[int(p["inliers"].sum()) for p in r["pairs"]],
                          ransac_iterations=[p["iterations"] for p in r["pairs"]],
                          pair_H=[p["H"] for p in r["pairs"]], settings=DEFAULTS)
        print(f"  {tag}: canvas {r['canvas']}, inliers {stats[tag]['inliers']}")
    save_stats("panorama", stats)


# --------------------------------------------------------------------------------------------
# E1a  Harris vs SIFT detector
# --------------------------------------------------------------------------------------------
def _score_known(fa, fb, T, ratio=0.8):
    m = match_ratio(fa[1], fb[1], ratio)
    ok = correct_matches(fa[0][:, :2], fb[0][:, :2], m, T)
    return dict(kp_a=len(fa[0]), kp_b=len(fb[0]), matches=len(m), correct=int(ok.sum()),
                precision=float(ok.mean()) if len(ok) else 0.0)


def _feat(gray, det, cfg):
    return sift_features(gray, cfg) if det == "sift" else harris_features(gray, cfg)


def e1a():
    rows = []
    f, c, g = frames("set1_frames")
    for det in ("harris", "sift"):
        # adjacent frames, scored against the OpenCV reference homography (3 px)
        for i in range(len(g) - 1):
            fa = _feat(g[i], det, FINAL_CFG); fb = _feat(g[i + 1], det, FINAL_CFG)
            r = _score_known(fa, fb, ref_H("set1_frames", i, i + 1)[0])
            rows.append(dict(detector=det, pair=f"adjacent {i}-{i+1}", **r))
        fa = _feat(g[1], det, FINAL_CFG)
        for s in FACTORS:
            small, T = downscaled_copy(g[1], s)
            rows.append(dict(detector=det, pair=f"downscaled {s}x", **_score_known(fa, _feat(small, det, FINAL_CFG), T)))
    for r in rows:
        print(f"  {r['detector']:6s} {r['pair']:16s} kp {r['kp_a']:5d} matches {r['matches']:5d} "
              f"correct {r['correct']:5d} precision {r['precision']:.2f}")
    save_stats("e1a", dict(rows=rows, note="ratio 0.8; adjacent pairs scored against an OpenCV "
                           "reference homography at 3 px, downscaled pairs with test_pairs.py (2 px)"), rows)
    pairs = [r["pair"] for r in rows if r["detector"] == "sift"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    x = np.arange(len(pairs))
    for k, (det, col) in enumerate((("harris", C2), ("sift", C1))):
        rr = [r for r in rows if r["detector"] == det]
        ax[0].bar(x + (k - 0.5) * 0.38, [r["correct"] for r in rr], 0.38, color=col, label="SIFT" if det == "sift" else "Harris")
        ax[1].bar(x + (k - 0.5) * 0.38, [r["precision"] for r in rr], 0.38, color=col)
    for a, t in zip(ax, ("정답 매칭 수", "정밀도")):
        a.set_xticks(x); a.set_xticklabels([p.replace("adjacent ", "인접 ").replace("downscaled ", "÷").replace("x", "") for p in pairs])
        a.set_title(t)
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e1a"), "e1a_detectors.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E1b  improving the SIFT descriptor
# --------------------------------------------------------------------------------------------
E1B_ORDER = ["win_scale", "interp_sample", "trilinear", "ori_refine", "gauss_weight", "clip",
             "refine", "upsample"]


def _e1b_eval(gray, pairs, cfg):
    fa = sift_features(gray, cfg)
    res = {}
    for name, img, T in pairs:
        res[name] = _score_known(fa, sift_features(img, cfg), T)
    tot = sum(r["correct"] for r in res.values())
    prec = float(np.mean([r["precision"] for r in res.values()]))
    return res, tot, prec


def e1b():
    f, c, g = frames("set1_frames")
    gray = g[1]
    pairs = [(f"down {s}x",) + downscaled_copy(gray, s) for s in FACTORS] + \
            [(f"rot {a}",) + rotated_copy(gray, a) for a in ANGLES]
    names = dict(IMPROVEMENTS)
    rows, steps = [], []
    cfg = make_cfg()
    res, tot, prec = _e1b_eval(gray, pairs, cfg)
    rows.append(dict(stage="lecture", change="-", kept="-", total_correct=tot, mean_precision=prec,
                     **{f"{k} correct": v["correct"] for k, v in res.items()},
                     **{f"{k} prec": v["precision"] for k, v in res.items()}))
    print(f"  lecture: total {tot} precision {prec:.2f}")
    # forward: add improvements one at a time, keep the ones that help
    for key in E1B_ORDER:
        trial = dict(cfg, **{key: True})
        r2, t2, p2 = _e1b_eval(gray, pairs, trial)
        keep = (t2 > tot and p2 >= prec - 0.02) or (p2 >= prec + 0.05 and t2 >= 0.9 * tot)
        rows.append(dict(stage="add", change=names[key], kept="yes" if keep else "no",
                         total_correct=t2, mean_precision=p2,
                         **{f"{k} correct": v["correct"] for k, v in r2.items()},
                         **{f"{k} prec": v["precision"] for k, v in r2.items()}))
        print(f"  + {names[key]:36s} total {t2:5d} ({t2 - tot:+5d}) precision {p2:.2f} ({p2 - prec:+.2f}) -> {'keep' if keep else 'drop'}")
        if keep:
            cfg, tot, prec = trial, t2, p2
    final = cfg
    kept = [k for k in E1B_ORDER if final[k]]
    # backward: remove each kept improvement from the final version
    for key in kept:
        trial = dict(final, **{key: False})
        r2, t2, p2 = _e1b_eval(gray, pairs, trial)
        rows.append(dict(stage="remove", change=names[key], kept="-", total_correct=t2, mean_precision=p2,
                         **{f"{k} correct": v["correct"] for k, v in r2.items()},
                         **{f"{k} prec": v["precision"] for k, v in r2.items()}))
        print(f"  - {names[key]:36s} total {t2:5d} ({t2 - tot:+5d}) precision {p2:.2f} ({p2 - prec:+.2f})")
    same = all(final[k] == FINAL_CFG[k] for k in E1B_ORDER)
    print(f"  final = {kept}; matches FINAL_CFG in features.py: {same}")
    save_stats("e1b", dict(rows=rows, final_kept=kept, final_cfg=final, matches_FINAL_CFG=same,
                           rule="keep if total correct rises with precision not lower by >0.02, or "
                                "precision rises by >=0.05 with total correct >= 90 % of before",
                           frame="set1_frames/frame_001.jpg", ratio=0.8), rows)
    # figure: per-pair correct matches lecture vs final
    lec = rows[0]; fin = [r for r in rows if r["stage"] == "add" and r["kept"] == "yes"][-1]
    pn = [p[0] for p in pairs]
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    x = np.arange(len(pn))
    ax[0].bar(x - 0.19, [lec[f"{p} correct"] for p in pn], 0.38, color=C2, label="강의 버전")
    ax[0].bar(x + 0.19, [fin[f"{p} correct"] for p in pn], 0.38, color=C1, label="최종 버전")
    ax[1].bar(x - 0.19, [lec[f"{p} prec"] for p in pn], 0.38, color=C2)
    ax[1].bar(x + 0.19, [fin[f"{p} prec"] for p in pn], 0.38, color=C1)
    for a, t in zip(ax, ("정답 매칭 수", "정밀도")):
        a.set_xticks(x); a.set_xticklabels([p.replace("down ", "÷").replace("rot ", "") + ("°" if p.startswith("rot") else "") for p in pn])
        a.set_title(t)
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e1b"), "e1b_lecture_vs_final.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E2  ratio test
# --------------------------------------------------------------------------------------------
def e2():
    setname = "set1_frames"
    n = len(frames(setname)[0])
    cp, prov = checkpoints(setname)
    rows = []
    for ratio in (None, 0.6, 0.75, 0.9):
        for i in range(n - 1):
            fa, fb = feats(setname, i), feats(setname, i + 1)
            p, q, m = match(fa, fb, ratio)
            r = ransac_homography(p, q, n_iter=500, tau=3.0, rng=0)
            w = r["inliers"].mean() if len(p) else 0
            ok = transfer_error(ref_H(setname, i, i + 1)[0], p, q) < 3
            rows.append(dict(ratio="off" if ratio is None else ratio, pair=f"{i}-{i+1}", matches=len(p),
                             inliers=int(r["inliers"].sum()), inlier_ratio=float(w),
                             correct_vs_reference=int(ok.sum()),
                             iterations_needed_p99=ransac_iterations_needed(w, 0.99),
                             enough_with_500=bool(ransac_iterations_needed(w, 0.99) <= 500),
                             checkpoint_error_px=cp_error(r["H"], cp[f"{i}-{i+1}"])))
    for r in rows:
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    save_stats("e2", dict(rows=rows, provisional_checkpoints=prov), rows)
    fig, ax = plt.subplots(1, 3, figsize=(8.5, 2.6))
    labels = ["off", "0.6", "0.75", "0.9"]
    for k, pair in enumerate(sorted({r["pair"] for r in rows})):
        rr = [r for r in rows if r["pair"] == pair]
        col = (C1, C2)[k % 2]
        ax[0].plot(labels, [r["matches"] for r in rr], "o-", color=col, label=f"쌍 {pair}")
        ax[0].plot(labels, [r["inliers"] for r in rr], "s--", color=col, alpha=0.6)
        ax[1].plot(labels, [r["inlier_ratio"] for r in rr], "o-", color=col)
        ax[2].semilogy(labels, [r["iterations_needed_p99"] for r in rr], "o-", color=col)
    ax[0].set_title("매칭 수(—) / 인라이어(- -)"); ax[1].set_title("인라이어 비율"); ax[2].set_title("필요한 RANSAC 반복 수 (p=0.99)")
    ax[0].legend(frameon=False, fontsize=7)
    for a in ax: a.set_xlabel("ratio 임계값")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e2"), "e2_ratio.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E3  homography: 4-point model vs refit, with/without normalisation
# --------------------------------------------------------------------------------------------
def _cond_A(p, q, normalize):
    if normalize:
        p, _ = normalize_points(p); q, _ = normalize_points(q)
    n = len(p); A = np.zeros((2 * n, 9))
    x, y, u, v = p[:, 0], p[:, 1], q[:, 0], q[:, 1]
    A[0::2, :3] = np.c_[x, y, np.ones(n)]; A[0::2, 6:] = -np.c_[u * x, u * y, u]
    A[1::2, 3:6] = np.c_[x, y, np.ones(n)]; A[1::2, 6:] = -np.c_[v * x, v * y, v]
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / s[-2]), [float(np.linalg.norm(A[:, j])) for j in range(9)]


def _dlt_f32(p, q, normalize):
    """The same DLT solved in single precision (as on a GPU / phone DSP), to expose conditioning."""
    from panorama.geometry import normalize_points as nps
    if normalize:
        pn, Tp = nps(p); qn, Tq = nps(q)
    else:
        pn, qn, Tp, Tq = p, q, np.eye(3), np.eye(3)
    n = len(p); A = np.zeros((2 * n, 9))
    x, y, u, v = pn[:, 0], pn[:, 1], qn[:, 0], qn[:, 1]
    A[0::2, :3] = np.c_[x, y, np.ones(n)]; A[0::2, 6:] = -np.c_[u * x, u * y, u]
    A[1::2, 3:6] = np.c_[x, y, np.ones(n)]; A[1::2, 6:] = -np.c_[v * x, v * y, v]
    _, _, Vt = np.linalg.svd(A.astype(np.float32))
    H = np.linalg.inv(Tq) @ Vt[-1].astype(np.float64).reshape(3, 3) @ Tp
    return H / H[2, 2]


def _dlt_eig(p, q, normalize, dtype):
    """DLT as in the lecture: h = eigenvector of A^T A with the smallest eigenvalue."""
    from panorama.geometry import normalize_points as nps
    if normalize:
        pn, Tp = nps(p); qn, Tq = nps(q)
    else:
        pn, qn, Tp, Tq = p, q, np.eye(3), np.eye(3)
    n = len(p); A = np.zeros((2 * n, 9))
    x, y, u, v = pn[:, 0], pn[:, 1], qn[:, 0], qn[:, 1]
    A[0::2, :3] = np.c_[x, y, np.ones(n)]; A[0::2, 6:] = -np.c_[u * x, u * y, u]
    A[1::2, 3:6] = np.c_[x, y, np.ones(n)]; A[1::2, 6:] = -np.c_[v * x, v * y, v]
    A = A.astype(dtype)
    _, V = np.linalg.eigh(A.T @ A)
    H = np.linalg.inv(Tq) @ V[:, 0].astype(np.float64).reshape(3, 3) @ Tp
    return H / H[2, 2]


def e3():
    rows = []
    for setname in ("set1_frames",):
        cp, prov = checkpoints(setname)
        n = len(frames(setname)[0])
        for i in range(n - 1):
            fa, fb = feats(setname, i), feats(setname, i + 1)
            p, q, _ = match(fa, fb, DEFAULTS["ratio"])
            pts = cp[f"{i}-{i+1}"]
            errs = {k: [] for k in ("4pt_norm", "4pt_raw", "refit_norm", "refit_raw", "refit_norm_f32", "refit_raw_f32")}
            for seed in range(10):
                r = ransac_homography(p, q, tau=3.0, rng=seed, refit=False)
                idx, inl = r["sample"], r["inliers"]
                for nm in (True, False):
                    t = "norm" if nm else "raw"
                    errs[f"4pt_{t}"].append(cp_error(dlt(p[idx], q[idx], nm), pts))
                    errs[f"refit_{t}"].append(cp_error(dlt(p[inl], q[inl], nm), pts))
                    errs[f"refit_{t}_f32"].append(cp_error(_dlt_f32(p[inl], q[inl], nm), pts))
            cn, coln = _cond_A(p[inl], q[inl], True)
            cr, colr = _cond_A(p[inl], q[inl], False)
            row = dict(pair=f"{i}-{i+1}", inliers=int(inl.sum()), cond_A_normalized=cn, cond_A_raw=cr,
                       col_norms_raw=[round(v, 1) for v in colr])
            for k, v in errs.items():
                row[f"{k}_mean"] = float(np.mean(v)); row[f"{k}_std"] = float(np.std(v))
            rows.append(row)
            print("  ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items() if k != "col_norms_raw"})
    # stress test: the same inliers of pair 0-1 with coordinates scaled as if the frames were
    # 3x / 6x larger, solved in float32 and float64, with and without normalisation
    p, q, _ = match(feats("set1_frames", 0), feats("set1_frames", 1), DEFAULTS["ratio"])
    r = ransac_homography(p, q, tau=3.0, rng=0, refit=False); inl = r["inliers"]
    scale_rows = []
    for sc in (1, 3, 6):
        S = np.diag([sc, sc, 1.0]); Si = np.linalg.inv(S)
        P, Q = p[inl] * sc, q[inl] * sc
        for nm in (True, False):
            scale_rows.append(dict(scale=sc, normalized=nm, cond_A=_cond_A(P, Q, nm)[0],
                                   cp_error_f64=cp_error(Si @ dlt(P, Q, nm) @ S, cp["0-1"]),
                                   cp_error_f32=cp_error(Si @ _dlt_f32(P, Q, nm) @ S, cp["0-1"]),
                                   cp_error_eig_f64=cp_error(Si @ _dlt_eig(P, Q, nm, np.float64) @ S, cp["0-1"]),
                                   cp_error_eig_f32=cp_error(Si @ _dlt_eig(P, Q, nm, np.float32) @ S, cp["0-1"])))
    for sr in scale_rows:
        print(f"   scale {sr['scale']} normalized {sr['normalized']!s:5s}: cond {sr['cond_A']:.3g}  f64 {sr['cp_error_f64']:.3f}  f32 {sr['cp_error_f32']:.3f}")
    save_stats("e3", dict(rows=rows, scale_test=scale_rows, provisional_checkpoints=prov, runs=10,
                          note="error = mean distance (px) between H(x) and the marked x' over the 5 check points; mean/std over 10 RANSAC seeds"), rows)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    keys = ["4pt_raw", "4pt_norm", "refit_raw", "refit_norm"]
    x = np.arange(len(keys))
    for k, r in enumerate(rows):
        ax.bar(x + (k - 0.5) * 0.38, [r[f"{kk}_mean"] for kk in keys], 0.38, yerr=[r[f"{kk}_std"] for kk in keys],
               color=(C1, C2)[k % 2], label=f"쌍 {r['pair']}", capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(["4점, 정규화 없음", "4점, 정규화", "재추정, 정규화 없음", "재추정, 정규화"])
    ax.set_ylabel("체크포인트 오차 (px)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e3"), "e3_homography.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E4  RANSAC iterations and threshold
# --------------------------------------------------------------------------------------------
def e4():
    setname = "set1_frames"
    cp, prov = checkpoints(setname)
    n = len(frames(setname)[0])
    rows = []
    for i in range(n - 1):
        p, q, _ = match(feats(setname, i), feats(setname, i + 1), DEFAULTS["ratio"])
        for it in (20, 100, 500):
            for tau in (1.0, 3.0, 10.0):
                inl_own, inl3, err, err4 = [], [], [], []
                for seed in range(10):
                    r = ransac_homography(p, q, n_iter=it, tau=tau, rng=1000 + seed)
                    inl_own.append(int(r["inliers"].sum()))
                    inl3.append(int((transfer_error(r["H"], p, q) < 3).sum()))
                    err.append(cp_error(r["H"], cp[f"{i}-{i+1}"]))
                    err4.append(cp_error(r["H4"], cp[f"{i}-{i+1}"]))
                rows.append(dict(pair=f"{i}-{i+1}", matches=len(p), iterations=it, tau=tau,
                                 inliers_mean=float(np.mean(inl_own)), inliers_var=float(np.var(inl_own)),
                                 inliers_at_3px_mean=float(np.mean(inl3)), inliers_at_3px_var=float(np.var(inl3)),
                                 cp_error_mean=float(np.mean(err)), cp_error_var=float(np.var(err)),
                                 cp_error_4pt_mean=float(np.mean(err4)), cp_error_4pt_var=float(np.var(err4))))
                rr = rows[-1]
                print(f"   {rr['pair']} it {it:3d} tau {tau:4.0f}: inliers {rr['inliers_mean']:6.1f} var {rr['inliers_var']:7.1f}  "
                      f"cp err {rr['cp_error_mean']:.2f} var {rr['cp_error_var']:.3f}  (4pt {rr['cp_error_4pt_mean']:.2f} var {rr['cp_error_4pt_var']:.2f})")
    save_stats("e4", dict(rows=rows, provisional_checkpoints=prov, runs=10, refit=True), rows)
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    for k, tau in enumerate((1.0, 3.0, 10.0)):
        rr = [r for r in rows if r["tau"] == tau and r["pair"] == "0-1"]
        ax[0].errorbar([20, 100, 500], [r["inliers_mean"] for r in rr], yerr=np.sqrt([r["inliers_var"] for r in rr]),
                       fmt="o-", color=(C1, C2, C3)[k], capsize=2, label=f"τ = {tau:g} px")
        ax[1].errorbar([20, 100, 500], [r["cp_error_4pt_mean"] for r in rr], yerr=np.sqrt([r["cp_error_4pt_var"] for r in rr]),
                       fmt="o-", color=(C1, C2, C3)[k], capsize=2)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("반복 횟수")
        a.set_xticks([20, 100, 500]); a.set_xticklabels(["20", "100", "500"]); a.minorticks_off()
    ax[0].set_title("인라이어 수 (자기 τ 기준), 쌍 0-1, ±1 표준편차"); ax[1].set_title("최선 4점 모델의 체크포인트 오차 (px)")
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e4"), "e4_ransac.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E5  warping
# --------------------------------------------------------------------------------------------
def e5():
    setname = "set1_frames"
    f, c, g = frames(setname)
    r = run_pipeline(g, c, keys=[os.path.relpath(x, ROOT) for x in f], compose=False)
    Tc, canvas = canvas_from_transforms(r["Ts"], [im.shape[:2] for im in c])
    rows, shots = [], {}
    for i, (im, T) in enumerate(zip(c, Tc)):
        fp = footprint(T, im.shape[:2], canvas)
        for meth in ("nearest", "bilinear"):
            t = time.time(); wf, wm, holes = forward_warp(im, T, canvas, meth); tf = time.time() - t
            rows.append(dict(frame=i, warp="forward", interp=meth, holes=int(holes.sum()),
                             holes_pct=100 * holes.sum() / fp.sum(), footprint_px=int(fp.sum()), seconds=tf))
            if i == 0:
                shots[f"forward {meth}"] = wf
            t = time.time(); wi, mi = inverse_warp(im, T, canvas, meth); ti = time.time() - t
            hi = fp & ~mi
            rows.append(dict(frame=i, warp="inverse", interp=meth, holes=int(hi.sum()),
                             holes_pct=100 * hi.sum() / fp.sum(), footprint_px=int(fp.sum()), seconds=ti))
            if i == 0:
                shots[f"inverse {meth}"] = wi
        # local area scale of the warp: |det J| at the frame's left and right edge
        h, w = im.shape[:2]
        rows[-1]["note"] = ""
    for rr in rows:
        print(f"   frame {rr['frame']} {rr['warp']:7s} {rr['interp']:8s} holes {rr['holes']:7d} ({rr['holes_pct']:.2f} %)")
    save_stats("e5", dict(rows=rows, canvas=canvas, reference=r["ref"]), rows)
    # figure: crop of frame 0 (the most stretched) in each mode
    # crop: the most textured 160x120 window in the left (most stretched) third of frame 0
    ref_img = shots["inverse bilinear"].mean(2)
    m = ref_img > 0
    xs = np.nonzero(m.any(0))[0]
    gy_, gx_ = np.gradient(ref_img)
    energy = np.hypot(gx_, gy_) * m
    best, y0, x0 = -1, 0, 0
    for yy in range(0, ref_img.shape[0] - 120, 20):
        for xx in range(xs.min(), xs.min() + (xs.max() - xs.min()) // 3, 20):
            win = m[yy:yy + 120, xx:xx + 160]
            if win.all():
                e = energy[yy:yy + 120, xx:xx + 160].sum()
                if e > best:
                    best, y0, x0 = e, yy, xx
    fig, ax = plt.subplots(1, 4, figsize=(9, 2.6))
    for a, k in zip(ax, ["forward nearest", "forward bilinear", "inverse nearest", "inverse bilinear"]):
        crop = shots[k][y0:y0 + 120, x0:x0 + 160]
        a.imshow(cv2.cvtColor(np.clip(crop, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.set_title({"forward nearest": "순방향, 최근접", "forward bilinear": "순방향, 쌍선형", "inverse nearest": "역방향, 최근접", "inverse bilinear": "역방향, 쌍선형"}[k]); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e5"), "e5_warping.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E6  blending
# --------------------------------------------------------------------------------------------
def e6():
    setname = "set1_frames"
    f, c, g = frames(setname)
    r = run_pipeline(g, c, keys=[os.path.relpath(x, ROOT) for x in f], compose=False)
    rows, panos = [], {}
    for band in (0, 10, 50, 200, "full"):
        I, M, Tc, canvas, parts, st = stitch(c, r["Ts"], band, "bilinear", return_parts=True)
        panos[band] = I
        save(os.path.join(out_dir("e6"), f"pano_band_{band}.jpg"), I)
        for k, s in enumerate(st):
            rows.append(dict(band=band, seam=k, **s))
            print(f"   band {str(band):5s} seam {k}: seam excess grad {s['seam_excess_grad']:6.2f}  ghost {s['ghost']:6.2f}")
    save_stats("e6", dict(rows=rows), rows)
    # crops across the first seam
    I0, M0, Tc, canvas, parts, _ = stitch(c, r["Ts"], 0, "bilinear", return_parts=True)
    ov = parts[0][1] & parts[1][1]
    # crops: the two 240x180 windows inside the overlap where the frames disagree most
    d = np.abs(parts[0][0].mean(2) - parts[1][0].mean(2)) * ov
    cands = []
    for yy in range(90, ov.shape[0] - 90, 30):
        for xx in range(120, ov.shape[1] - 120, 30):
            if ov[yy - 90:yy + 90, xx - 120:xx + 120].mean() > 0.95:
                cands.append((d[yy - 90:yy + 90, xx - 120:xx + 120].mean(), yy, xx))
    cands.sort(reverse=True)
    picks = [cands[0]]
    for cnd in cands[1:]:
        if abs(cnd[1] - picks[0][1]) > 200 or abs(cnd[2] - picks[0][2]) > 260:
            picks.append(cnd); break
    fig, ax = plt.subplots(2, 5, figsize=(10, 4.2))
    for j, band in enumerate((0, 10, 50, 200, "full")):
        for k, (_, yy, xm) in enumerate(picks):
            crop = panos[band][yy - 90:yy + 90, xm - 120:xm + 120]
            ax[k, j].imshow(cv2.cvtColor(np.clip(crop, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
            ax[k, j].axis("off")
        ax[0, j].set_title(f"밴드 {band} px" if band != "full" else "밴드 = 겹친 영역 전체")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e6"), "e6_blending.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E7  frame interval
# --------------------------------------------------------------------------------------------
LAST_SRC = 300


def e7():
    # correspondences between source frames 0 and LAST_SRC, verified by the OpenCV reference
    g5 = frames("set1_every5")[2]
    rows = []
    s = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = s.detectAndCompute(g5[0], None)
    k2, d2 = s.detectAndCompute(g5[LAST_SRC // 5], None)
    mm = cv2.BFMatcher().knnMatch(d2, d1, k=2)
    good = [m for m, n2 in mm if m.distance < 0.75 * n2.distance]
    P_last = np.float32([k2[m.queryIdx].pt for m in good]); P_0 = np.float32([k1[m.trainIdx].pt for m in good])
    Hd, inl = cv2.findHomography(P_last, P_0, cv2.USAC_MAGSAC, 2.0, maxIters=50000, confidence=0.9999)
    inl = inl.ravel().astype(bool)
    P_last, P_0 = P_last[inl].astype(float), P_0[inl].astype(float)
    print(f"   direct correspondences frame 0 <-> {LAST_SRC}: {len(P_last)}")
    for N in (5, 15, 30, 60):
        setname = f"set1_every{N}"
        n_use = LAST_SRC // N + 1
        inls, fails = [], 0
        Hs = []
        t = time.time()
        for i in range(n_use - 1):
            p, q, _ = match(feats(setname, i), feats(setname, i + 1), DEFAULTS["ratio"])
            r = estimate_pair(p, q, rng=i)
            inls.append(int(r["inliers"].sum()))
            Hs.append(r["H"])
        Ts = chain_to_reference(Hs, 0)
        e = transfer_error(Ts[-1], P_last, P_0)
        # also the drift of the image centre of the last frame relative to the direct estimate
        ctr = np.array([[639.5, 359.5]])
        drift = float(np.linalg.norm(apply_h(Ts[-1], ctr) - apply_h(Hd, ctr)))
        rows.append(dict(interval=N, pairs=n_use - 1, inliers_mean=float(np.mean(inls)),
                         inliers_min=int(np.min(inls)), inliers_max=int(np.max(inls)),
                         acc_error_mean_px=float(e.mean()), acc_error_median_px=float(np.median(e)),
                         acc_error_max_px=float(e.max()), centre_drift_px=drift, seconds=time.time() - t,
                         inliers_per_pair=inls))
        rr = rows[-1]
        print(f"   every {N:2d}: {rr['pairs']:2d} pairs, inliers mean {rr['inliers_mean']:.0f} min {rr['inliers_min']}, "
              f"accumulated error at frame {LAST_SRC}: mean {rr['acc_error_mean_px']:.2f} px, median {rr['acc_error_median_px']:.2f}")
    save_stats("e7", dict(rows=rows, last_src_frame=LAST_SRC, direct_correspondences=len(P_last),
                          note="accumulated error = distance between T_chain(x_last) and its directly matched point in "
                               "frame 0, over correspondences verified by an OpenCV reference homography (cross-check only)"),
               [{k: v for k, v in r.items() if k != "inliers_per_pair"} for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6))
    Ns = [r["interval"] for r in rows]
    ax[0].plot(Ns, [r["inliers_mean"] for r in rows], "o-", color=C1, label="평균")
    ax[0].plot(Ns, [r["inliers_min"] for r in rows], "s--", color=C2, label="최소")
    ax[0].set_title("쌍당 인라이어 수"); ax[0].legend(frameon=False)
    ax[1].plot(Ns, [r["acc_error_mean_px"] for r in rows], "o-", color=C1, label="평균")
    ax[1].plot(Ns, [r["acc_error_median_px"] for r in rows], "s--", color=C3, label="중앙값")
    ax[1].set_title(f"원본 프레임 {LAST_SRC}에서의 누적 오차 (px)"); ax[1].legend(frameon=False)
    for a in ax: a.set_xlabel("프레임 간격"); a.set_xticks(Ns)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e7"), "e7_interval.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E8  reference frame
# --------------------------------------------------------------------------------------------
def _quad_area(T, h, w):
    c = apply_h(T, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
    x, y = c[:, 0], c[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def e8():
    rows, figs = [], []
    for setname in ("set1_frames", "set1_every30"):
        f, c, g = frames(setname)
        keys = [os.path.relpath(x, ROOT) for x in f]
        r = run_pipeline(g, c, keys=keys, compose=False)
        Hs = [p["H"] for p in r["pairs"]]
        h, w = g[0].shape
        for ref_name, ref in (("first", 0), ("middle", (len(g) - 1) // 2)):
            Ts = chain_to_reference(Hs, ref)
            Tc, canvas = canvas_from_transforms(Ts, [im.shape[:2] for im in c])
            stretch = [_quad_area(T, h, w) / (h * w) for T in Ts]
            rows.append(dict(frames=setname, reference=ref_name, ref_index=ref, canvas_h=canvas[0], canvas_w=canvas[1],
                             canvas_mpx=canvas[0] * canvas[1] / 1e6, stretch_first=stretch[0], stretch_last=stretch[-1],
                             stretch_max=max(stretch), stretch_all=[round(s, 3) for s in stretch]))
            rr = rows[-1]
            print(f"   {setname:13s} ref {ref_name:6s}: canvas {canvas[1]}x{canvas[0]}  stretch first {rr['stretch_first']:.2f} last {rr['stretch_last']:.2f}")
            # very large canvases are rendered at reduced scale (the statistics use full scale)
            sc = min(1.0, 4000.0 / max(canvas))
            Ts_r = [np.diag([sc, sc, 1.0]) @ T for T in Ts]
            I, M, _ = stitch(c, Ts_r, DEFAULTS["band"])
            rr["rendered_scale"] = sc
            save(os.path.join(out_dir("e8"), f"{setname}_ref_{ref_name}.jpg"), I)
            if setname == "set1_frames":
                figs.append((ref_name, I, sc))
    save_stats("e8", dict(rows=rows), [{k: v for k, v in r.items() if k != "stretch_all"} for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for a, (nm, I, sc) in zip(ax, figs):
        a.imshow(cv2.cvtColor(np.clip(I, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
        a.set_title(("기준 = 첫 프레임" if nm == "first" else "기준 = 가운데 프레임") + (f" ({sc:.2f}배로 축소해 표시)" if sc < 1 else "")); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e8"), "e8_reference.png")); plt.close(fig)


# --------------------------------------------------------------------------------------------
# E9  parallax (Set 2)
# --------------------------------------------------------------------------------------------
def e9():
    rows = []
    for setname in ("set1_every30", "set2_every30"):
        n = len(frames(setname)[0])
        for i in range(n - 1):
            p, q, _ = match(feats(setname, i), feats(setname, i + 1), DEFAULTS["ratio"])
            r = estimate_pair(p, q, rng=i)
            res = transfer_error(r["H"], p, q) if r["H"] is not None else np.full(len(p), np.nan)
            # where the single homography holds: inlier ratio in the upper part of the frame
            # (ceiling, far windows) and in the lower part (tables and chairs within 1-2 m)
            upper = p[:, 1] < 360
            inl = r["inliers"]
            ir_up = float(inl[upper].mean()) if upper.any() else np.nan
            ir_lo = float(inl[~upper].mean()) if (~upper).any() else np.nan
            rows.append(dict(set=setname.split("_")[0], pair=f"{i}-{i+1}", matches=len(p), inliers=int(r["inliers"].sum()),
                             inlier_ratio=float(r["inliers"].mean()) if len(p) else 0,
                             median_residual_px=float(np.nanmedian(res)) if len(p) else np.nan,
                             inlier_ratio_upper=ir_up, inlier_ratio_lower=ir_lo))
    for rr in rows:
        print(f"   {rr['set']} {rr['pair']:5s} matches {rr['matches']:4d} inliers {rr['inliers']:4d} ratio {rr['inlier_ratio']:.2f} "
              f"upper {rr['inlier_ratio_upper']:.2f} lower {rr['inlier_ratio_lower']:.2f}")
    summ = {}
    for s in ("set1", "set2"):
        rr = [r for r in rows if r["set"] == s]
        summ[s] = dict(inlier_ratio_mean=float(np.mean([r["inlier_ratio"] for r in rr])),
                       inliers_mean=float(np.mean([r["inliers"] for r in rr])),
                       inlier_ratio_upper_mean=float(np.nanmean([r["inlier_ratio_upper"] for r in rr])),
                       inlier_ratio_lower_mean=float(np.nanmean([r["inlier_ratio_lower"] for r in rr])))
    print("  ", summ)
    # one Set 2 pair drawn: inliers green, outliers red
    setname = "set2_every30"
    f, c, g = frames(setname)
    i = 6
    p, q, _ = match(feats(setname, i), feats(setname, i + 1), DEFAULTS["ratio"])
    r = estimate_pair(p, q, rng=i)
    vis = c[i].copy()
    for (x, y), (u, v), ok in zip(p, q, r["inliers"]):
        col = (60, 180, 60) if ok else (40, 40, 220)
        cv2.line(vis, (int(x), int(y)), (int(u), int(v)), col, 2, cv2.LINE_AA)
        cv2.circle(vis, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
    save(os.path.join(out_dir("e9"), "e9_set2_pair_matches.jpg"), vis)
    # Set 2 panorama with all frames and with the default frames
    r2 = run_pipeline(g, c, keys=[os.path.relpath(x, ROOT) for x in f])
    save(os.path.join(out_dir("e9"), "e9_set2_every30_panorama.jpg"), r2["pano"])
    summ["set2_every30_canvas"] = r2["canvas"]
    # hand-marked check points of the default Set 2 pair vs. the default Set 1 pairs
    cpe = {}
    for sn in ("set1_frames", "set2_frames"):
        cp, prov = checkpoints(sn)
        n = len(frames(sn)[0])
        for i in range(n - 1):
            p, q, _ = match(feats(sn, i), feats(sn, i + 1), DEFAULTS["ratio"])
            rr = estimate_pair(p, q, rng=i)
            e = transfer_error(rr["H"], cp[f"{i}-{i+1}"][:, :2], cp[f"{i}-{i+1}"][:, 2:])
            cpe[f"{sn.split('_')[0]} {i}-{i+1}"] = dict(inliers=int(rr["inliers"].sum()), matches=len(p),
                                                       cp_errors_px=[round(float(x), 1) for x in e],
                                                       cp_error_mean_px=float(e.mean()), provisional=prov)
    print("  ", cpe)
    summ["checkpoint_errors_default_pairs"] = cpe
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
    for k, (s, col) in enumerate((("set1", C1), ("set2", C5))):
        rr = [r for r in rows if r["set"] == s]
        ax[0].plot(range(len(rr)), [r["inlier_ratio"] for r in rr], "o-", color=col, label=s.replace("set", "Set "))
        ax[1].plot(range(len(rr)), [r["inlier_ratio_upper"] for r in rr], "o-", color=col)
        ax[1].plot(range(len(rr)), [r["inlier_ratio_lower"] for r in rr], "s--", color=col, alpha=0.7)
    ax[0].set_title("쌍별 인라이어 비율 (30프레임 간격)"); ax[0].legend(frameon=False)
    ax[1].set_title("인라이어 비율: 위쪽 절반(—) / 아래쪽 절반(- -)")
    for a in ax: a.set_xlabel("쌍 번호")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir("e9"), "e9_parallax.png")); plt.close(fig)
    save_stats("e9", dict(rows=rows, summary=summ), rows)
