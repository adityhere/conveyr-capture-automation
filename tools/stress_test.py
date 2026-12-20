"""Stress test: the full pipeline over a grid of blur, belt speed, carton spacing and noise.

Reports every run where the number of captures is not one per carton, where a capture's
record holds a barcode value from another carton, or where a captured label has no final
("closed") record. Usage:  python tools/stress_test.py [--quick]
"""

import argparse
import itertools
import statistics
import sys
from multiprocessing import Pool

from conveyor_capture.config import load_config
from conveyor_capture.pipeline import Pipeline
from conveyor_capture.simulate import DEMO_CARTONS, conveyor_frames

TRUTH = [set(c) for c in DEMO_CARTONS]


def run_one(params):
    blur, deblur, speed, spacing, seed = params
    cfg = load_config(None, {"calibration_file": None, "deblur": {"enabled": deblur}})
    p = Pipeline(cfg)
    trig, closed, ms = [], {}, []
    for frame, t in conveyor_frames(DEMO_CARTONS, blur_px=blur, speed_px=speed, spacing_px=spacing, seed=seed):
        r = p.process(frame, t)
        ms.append(r.process_ms)
        trig += [e for e in r.events if e.kind == "trigger"]
        closed.update({e.track_id: e for e in r.events if e.kind == "closed"})
    closed.update({e.track_id: e for e in p.flush(1e9)})
    read = wrong = closed_ok = 0
    for i, e in enumerate(trig[:len(TRUTH)]):
        ce = closed.get(e.track_id)
        vals = set(ce.values) if ce else set(e.values)
        closed_ok += bool(ce and ce.reason == "triggered")
        read += len(vals & TRUTH[i])
        wrong += len(vals - TRUTH[i])
    return dict(blur=blur, deblur=deblur, speed=speed, spacing=spacing, seed=seed, captures=len(trig),
                read=read, wrong=wrong, closed_ok=closed_ok, ms=statistics.mean(ms), ms_max=max(ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller grid")
    args = ap.parse_args()
    blurs = (0, 3, 5, 8) if args.quick else (0, 2, 3, 4, 5, 6, 8, 12)
    seeds = (1,) if args.quick else (1, 2)
    grid = list(itertools.product(blurs, (False, True), (14, 22, 30), (120, 260), seeds))
    with Pool() as pool:
        rows = pool.map(run_one, grid)
    n = len(TRUTH)
    problems = [r for r in rows if r["captures"] != n or r["wrong"] or r["closed_ok"] != n]
    print("Problem runs:")
    for r in problems:
        print("  ", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nValues read (of {4 * n}, mean over speeds/spacings/seeds), deblur off -> on; ms per frame")
    for b in blurs:
        off = [r for r in rows if r["blur"] == b and not r["deblur"]]
        on = [r for r in rows if r["blur"] == b and r["deblur"]]
        print(f"  blur {b:2d}px: read {statistics.mean(r['read'] for r in off):4.1f} -> "
              f"{statistics.mean(r['read'] for r in on):4.1f}   ms {statistics.mean(r['ms'] for r in off):4.1f} -> "
              f"{statistics.mean(r['ms'] for r in on):4.1f} (max {max(r['ms_max'] for r in on):4.1f})")
    bad_count = sum(r["captures"] != n for r in rows)
    print(f"\nruns {len(rows)}, wrong capture count {bad_count}, wrong values {sum(r['wrong'] for r in rows)}, "
          f"missing closed records {sum(n - r['closed_ok'] for r in rows)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
