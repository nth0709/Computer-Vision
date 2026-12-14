# Panorama from a smartphone video: Computer Vision term project

A panorama pipeline written in NumPy (key-point detection, description, matching, DLT + RANSAC,
chaining, warping and blending), plus the comparison experiments E1a–E9 on our own footage.
OpenCV is used only for video/image I/O, colour conversion and drawing, and as an independent
cross-check (`panorama/reference.py`). It is never used inside the pipeline.

## Setup

```bash
pip install -r requirements.txt          # numpy, opencv-python, matplotlib
```

## Reproduce everything

```bash
# 1. frames (already included in data/; this regenerates them)
cd data
python ../tools/extract_frames.py videos/SET1.mp4 -o set1_frames
python ../tools/extract_frames.py videos/SET2.mp4 --set 2 -o set2_frames
for n in 5 15 30 60; do python ../tools/extract_frames.py videos/SET1.mp4 --every $n -o set1_every$n; done
python ../tools/extract_frames.py videos/SET2.mp4 --set 2 --every 30 -o set2_every30
cd ..

# 2. hand-marked check points (five per adjacent pair, Section 2.3); ours are in data/checkpoints/
python tools/build_checkpoint_marker.py   # browser tool, no install: open checkpoint_marker.html
# or, with an OpenCV GUI:
python tools/mark_checkpoints.py data/set1_frames data/checkpoints/set1.json

# 3. panoramas and experiments: one flag each
python run.py --panorama
python run.py --e1a      # Harris vs SIFT detector
python run.py --e1b      # SIFT descriptor improvements (forward selection + ablation)
python run.py --e2       # ratio test
python run.py --e3       # 4-point vs refit, with/without normalisation
python run.py --e4       # RANSAC iterations x threshold, 10 runs
python run.py --e5       # forward vs inverse warping, nearest vs bilinear
python run.py --e6       # blending band width
python run.py --e7       # frame interval
python run.py --e8       # reference frame
python run.py --e9       # parallax (Set 2)
python run.py --all      # everything, about 8 minutes on two CPU cores

# 4. report: tables from the statistics, then the Word file (open in Word, save as PDF)
python report/make_tables.py
node report/build_report.js        # needs `npm install docx`; writes report/report.docx
```

Results: `results/<experiment>/stats.json` and `stats.csv` (every number in the report), plus figures.
Final panoramas: `results/panorama/`. Detected features are cached in `cache/`, which can be deleted at any time.

Check-point errors (E2–E4, E9) use the hand-marked points in `data/checkpoints/set1.json` and
`set2.json`. Without those files the code falls back to provisional points made from an OpenCV
reference homography and records `"provisional_checkpoints": true` in `stats.json`.

## Layout

| Step | Code |
|---|---|
| Gaussian filtering, gradients, resampling | `panorama/imgproc.py` |
| Harris, SIFT detector and descriptor (E1b options in `LECTURE_CFG` / `FINAL_CFG`) | `panorama/features.py` |
| Ratio-test matching, DLT, RANSAC, chaining | `panorama/geometry.py` |
| Canvas, inverse/forward warping, alpha blending | `panorama/compose.py` |
| The pipeline, one function per step, and the default settings | `panorama/pipeline.py` |
| Experiments | `experiments.py` (called by `run.py`) |
| Provided scripts | `tools/extract_frames.py`, `tools/test_pairs.py` |
| Check-point marking tools | `tools/build_checkpoint_marker.py` (browser), `tools/mark_checkpoints.py` (OpenCV) |
| Report (Korean): text, Word builder, table generator | `report/content.js`, `report/build_report.js`, `report/make_tables.py` |
| Final report | `report/report.docx`, `report/report.pdf` |

## Data

* `data/videos/SET1.mp4`, `SET2.mp4`: the original videos (1920×1080, 30 fps, HEVC)
* `data/set*_frames`, `data/set*_every*`: the extracted frames, each folder with `summary.json` and `manifest.csv`
* `data/checkpoints/`: the check points (JSON, `{"0-1": [[x, y, x', y'], ...]}`)

## References

Course lectures 3, 5, 6, 7; Lowe 2004 (SIFT and the E1b improvements); Hartley & Zisserman 2003
(DLT normalisation); Fischler & Bolles 1981 (RANSAC). The orientation-histogram
smoothing follows the OpenCV SIFT source. No code was copied.
