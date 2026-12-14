#!/usr/bin/env python3
"""Write report/tables/*.json from results/*/stats.json, so every number in the report's tables
comes from the submitted statistics files. build_report.js puts them into the Word report.

Each table: {"head": [[[text, colspan], ...], ...], "rows": [[text, ...], ...], "rules": [row index, ...]}
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "tables")
os.makedirs(OUT, exist_ok=True)


def S(e):
    return json.load(open(os.path.join(ROOT, "results", e, "stats.json"), encoding="utf-8"))


def f(x, d=2):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{d}f}" if abs(x) >= 1000 else f"{x:.{d}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def H(*cols):
    """one header row; a column is "text" or ("text", colspan)"""
    return [[c, 1] if isinstance(c, str) else [c[0], c[1]] for c in cols]


def write(name, head, rows, rules=()):
    json.dump(dict(head=head, rows=rows, rules=list(rules)),
              open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# check points of the default pairs (from E9)
cpe = S("e9")["summary"]["checkpoint_errors_default_pairs"]
write("cp", [H("쌍", "매칭", "인라이어", "점 5개 각각의 오차 (px)", "평균")],
      [[k.replace("set", "Set "), f(v["matches"]), f(v["inliers"]), ", ".join(f"{x:.1f}" for x in v["cp_errors_px"]),
        f(v["cp_error_mean_px"], 1)] for k, v in cpe.items()])

# E1a
d = S("e1a")["rows"]
rows = []
for p in [r["pair"] for r in d if r["detector"] == "sift"]:
    h = next(r for r in d if r["detector"] == "harris" and r["pair"] == p)
    s = next(r for r in d if r["detector"] == "sift" and r["pair"] == p)
    rows.append([p.replace("adjacent", "인접").replace("downscaled ", "축소 ÷").replace("x", ""),
                 f(h["kp_a"]), f(h["matches"]), f(h["correct"]), f(h["precision"]),
                 f(s["kp_a"]), f(s["matches"]), f(s["correct"]), f(s["precision"])])
write("e1a", [H("", ("Harris (고정 스케일)", 4), ("SIFT (DoG)", 4)),
              H("쌍", "키포인트", "매칭", "정답", "정밀도", "키포인트", "매칭", "정답", "정밀도")], rows)

# E1b
KO = {"I1": "I1 그래디언트 쌍선형 보간", "I2": "I2 창 크기 ∝ σ", "I3": "I3 가우시안 창 가중치",
      "I4": "I4 이웃 칸에 나눠 넣기", "I5": "I5 0.2에서 자르고 재정규화", "I6": "I6 주 방향 정밀화",
      "I7": "I7 위치 보정 + 에지 제거", "I8": "I8 입력 영상 2배 확대"}
d = S("e1b")["rows"]
pn = ["down 1.5x", "down 2.0x", "down 3.0x", "rot 15", "rot 30", "rot 90"]
rows, rules = [], []
adds = [x for x in d if x["stage"] == "add"]
for r in d:
    if r["stage"] == "lecture":
        lab = "강의 버전"
    else:
        lab = ("+ " if r["stage"] == "add" else "− ") + KO[r["change"][:2]]
        if r["stage"] == "add":
            lab += " (유지)" if r["kept"] == "yes" else " (제외)"
    rows.append([lab] + [f"{r[p + ' correct']:,} / {r[p + ' prec']:.2f}" for p in pn] +
                [f(r["total_correct"]), f(r["mean_precision"])])
    if r is adds[-1]:
        rules.append(len(rows))
write("e1b", [H("버전", "÷1.5", "÷2", "÷3", "15°", "30°", "90°", "합계", "정밀도")], rows, rules)

# E2
d = S("e2")
write("e2", [H("ratio", "쌍", "매칭", "인라이어", "인라이어 비율", "정답†", "필요 반복 수", "500회로 충분", "체크포인트 오차")],
      [["끔" if r["ratio"] == "off" else str(r["ratio"]), r["pair"], f(r["matches"]), f(r["inliers"]), f(r["inlier_ratio"]),
        f(r["correct_vs_reference"]), f(r["iterations_needed_p99"]), "예" if r["enough_with_500"] else "아니오",
        f(r["checkpoint_error_px"])] for r in d["rows"]])

# E3
d = S("e3")
write("e3", [H("쌍", "인라이어", "cond 원좌표", "cond 정규화", "4점 원좌표", "4점 정규화", "재계산 원좌표", "재계산 정규화")],
      [[r["pair"], f(r["inliers"]), f"{r['cond_A_raw']:.1e}", f(r["cond_A_normalized"])] +
       [f"{r[k + '_mean']:.2f} ± {r[k + '_std']:.2f}" for k in ("4pt_raw", "4pt_norm", "refit_raw", "refit_norm")]
       for r in d["rows"]])
write("e3_scale", [H("좌표 배율", "정규화", "cond(A)", "SVD 64비트", "SVD 32비트", "AᵀA 64비트", "AᵀA 32비트")],
      [[f"{r['scale']}배", "예" if r["normalized"] else "아니오", f"{r['cond_A']:.1e}", f(r["cp_error_f64"]),
        f(r["cp_error_f32"]), f(r["cp_error_eig_f64"]), f(r["cp_error_eig_f32"])] for r in d["scale_test"]])

# E4
d = S("e4")
rows = []
for it in (20, 100, 500):
    for tau in (1.0, 3.0, 10.0):
        row = [f(it), f(tau, 0)]
        for pair in ("0-1", "1-2"):
            r = next(x for x in d["rows"] if x["pair"] == pair and x["iterations"] == it and x["tau"] == tau)
            row += [f"{r['inliers_mean']:.0f} ({r['inliers_var']:.0f})", f"{r['cp_error_4pt_mean']:.2f} ({r['cp_error_4pt_var']:.2f})",
                    f"{r['cp_error_mean']:.2f} ({r['cp_error_var']:.2f})"]
        rows.append(row)
write("e4", [H("", "", ("쌍 0-1", 3), ("쌍 1-2", 3)),
             H("반복", "τ", "인라이어", "4점 오차", "재계산 오차", "인라이어", "4점 오차", "재계산 오차")], rows)

# E5
d = S("e5")["rows"]
rows = []
for fr in sorted({r["frame"] for r in d}):
    g = {(r["warp"], r["interp"]): r for r in d if r["frame"] == fr}
    rows.append([str(fr), f(g[("forward", "nearest")]["footprint_px"])] +
                [f"{g[k]['holes']:,} ({g[k]['holes_pct']:.1f}%)" for k in
                 (("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear"))])
write("e5", [H("프레임", "영역 픽셀 수", "순방향 최근접", "순방향 쌍선형", "역방향 최근접", "역방향 쌍선형")], rows)

# E6
d = S("e6")["rows"]
rows = []
for b in (0, 10, 50, 200, "full"):
    rr = [r for r in d if r["band"] == b]
    rows.append(["겹친 영역 전체" if b == "full" else str(b)] + [f(r["seam_excess_grad"]) for r in rr] + [f(r["ghost"]) for r in rr])
write("e6", [H("", ("이음매 밝기 변화", 2), ("고스팅", 2)), H("밴드 (px)", "이음매 1", "이음매 2", "이음매 1", "이음매 2")], rows)

# E7
d = S("e7")
write("e7", [H("간격", "쌍 수", "인라이어 평균", "인라이어 최소", "오차 평균", "오차 중앙값", "오차 최대")],
      [[f(r["interval"]), f(r["pairs"]), f(r["inliers_mean"], 0), f(r["inliers_min"]), f(r["acc_error_mean_px"]),
        f(r["acc_error_median_px"]), f(r["acc_error_max_px"])] for r in d["rows"]])

# E8
d = S("e8")["rows"]
write("e8", [H("프레임", "기준", "캔버스 (px)", "Mpx", "늘어남(처음)", "늘어남(마지막)", "늘어남(최대)")],
      [[{"set1_frames": "기본 3프레임", "set1_every30": "30간격 13프레임"}[r["frames"]],
        {"first": "첫 프레임", "middle": "가운데"}[r["reference"]], f"{r['canvas_w']:,} × {r['canvas_h']:,}",
        f(r["canvas_mpx"], 1), f(r["stretch_first"]), f(r["stretch_last"]), f(r["stretch_max"])] for r in d])

# E9
sm = S("e9")["summary"]
write("e9", [H("30프레임 간격", "쌍당 인라이어", "인라이어 비율", "위쪽 절반", "아래쪽 절반")],
      [[s.replace("set", "Set "), f(sm[s]["inliers_mean"], 0), f(sm[s]["inlier_ratio_mean"]),
        f(sm[s]["inlier_ratio_upper_mean"]), f(sm[s]["inlier_ratio_lower_mean"])] for s in ("set1", "set2")])
print("tables written to", OUT)
