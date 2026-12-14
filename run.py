#!/usr/bin/env python3
"""Run the panorama pipeline and every experiment of the term project.

    python run.py --panorama        # final panoramas for Set 1 and Set 2
    python run.py --e1a             # one flag per experiment: --e1a --e1b --e2 ... --e9
    python run.py --all             # everything (about 5 minutes on a laptop)

Statistics go to results/<experiment>/stats.json (+ .csv), figures to results/<experiment>/*.png.
"""
import argparse, sys, time
import experiments as E

EXPS = ["panorama", "e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for e in EXPS:
        ap.add_argument(f"--{e}", action="store_true", help=f"run {e}")
    ap.add_argument("--all", action="store_true", help="run everything")
    a = ap.parse_args()
    todo = [e for e in EXPS if a.all or getattr(a, e)]
    if not todo:
        ap.print_help(); sys.exit(0)
    for e in todo:
        t = time.time()
        print(f"=== {e} ===", flush=True)
        getattr(E, e)()
        print(f"    done in {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
