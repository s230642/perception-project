"""Headless evaluation of the 3D tracker (detect_sequence3D_roi_WithKalman) with different detectors.

There is no ground truth, so the metrics are proxies:
  detection rate   frames where the detector returned a box
  update rate      frames where the Kalman filter got a full or partial update
  longest coast    longest run of frames without an update between two updates (e.g. occlusion)
  innovation       |measurement - prediction| on full updates (m): how far each detection is from
                   where the filter expected it. Big values = jumps or false detections
  jitter           median |second difference| of the filtered track on updated frames
                   (mm/frame^2): how smooth it is
  vs bgsub         mean distance between this track and the background-subtraction track (m),
                   and mean IoU of the boxes on frames where both detected something
Outputs per-frame CSVs, summary.csv/.md and trajectory plots in --out.

    python evaluate.py                                   # all 4 sequences, all detectors
    python evaluate.py --datasets data/2_obstacle --detectors bgsub flow_sparse
    python evaluate.py --detectors bgsub signed --background first --out results_first
"""
import argparse
import contextlib
import csv
import io
import os
import time
from glob import glob
from multiprocessing import Pool

import cv2
import numpy as np

from detect_robot import detect_sequence3D_roi_WithKalman, detect_signed
from flow_detect import DenseFlowDetector, SparseFlowDetector
from getDepthImage import median_background

DATASETS = ["data/1_no_obstacle", "data/2_obstacle", "data/3_curved_bend", "data/4_circle"]

DETECTORS = {
    "bgsub": lambda: None,                 # None = the tracker's default detect()
    "flow_sparse": SparseFlowDetector,
    "flow_dense": DenseFlowDetector,
    "signed": lambda: detect_signed,       # only pixels that got darker than the background
}
UPDATED = ("full", "partial")

# categorical slots 1-4 (blue, orange, aqua, yellow); fixed per detector, never cycled. Slots 1-3 are
# CVD-safe together; yellow and orange are close, so compare signed against bgsub rather than all four
COLORS = {"bgsub": "#257de0", "flow_sparse": "#f47230", "flow_dense": "#00b894", "signed": "#f2a600"}
MARKERS = {"bgsub": "o", "flow_sparse": "s", "flow_dense": "^", "signed": "D"}


def run(dataset, detector_name, calib_path="stereo_calibration.json", num_disparities=128, background_mode="median"):
    """Run the tracker headless on one sequence; returns (per-frame records, seconds).
    background_mode: "median" over the sequence, or "first" = the tracker uses the first frame."""
    cv2.setNumThreads(1)
    lefts = sorted(glob(f"{dataset}/left/*.png"))
    rights = sorted(glob(f"{dataset}/right/*.png"))
    pairs = ((cv2.imread(l), cv2.imread(r)) for l, r in zip(lefts, rights))
    records = []
    with contextlib.redirect_stdout(io.StringIO()):          # the tracker prints every frame
        background = median_background(dataset, calib_path) if background_mode == "median" else None
        t0 = time.perf_counter()
        detect_sequence3D_roi_WithKalman(pairs, calib_path=calib_path, background=background,
                                         detector=DETECTORS[detector_name](),
                                         on_frame=records.append, show=False,
                                         num_disparities=num_disparities)
        seconds = time.perf_counter() - t0
    return records, seconds


def _job(args):
    dataset, det, num_disparities, background_mode = args
    records, seconds = run(dataset, det, num_disparities=num_disparities, background_mode=background_mode)
    return dataset, det, records, seconds


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def initialised(rec):
    return rec["state"][2] > 0


def metrics(records, seconds, reference=None):
    n = len(records)
    status = [r["status"] for r in records]
    m = {
        "frames": n,
        "detection_rate": sum(r["box"] is not None for r in records) / n,
        "update_rate": sum(s in UPDATED for s in status) / n,
        "fps": n / seconds,
    }
    for s in ("full", "partial", "skip", "no_depth", "reset", "none"):
        m[f"n_{s}"] = status.count(s)

    # gaps BETWEEN updates only (e.g. the occlusion in seq 2), not the filter coasting on after
    # the robot has left the frame for good
    upd = [i for i, s in enumerate(status) if s in UPDATED]
    m["longest_coast"] = max((b - a - 1 for a, b in zip(upd, upd[1:])), default=0)
    m["first_update"] = upd[0] if upd else -1

    innov = [np.linalg.norm(np.subtract(r["meas"], r["pred"]))
             for r in records if r["status"] == "full" and r["pred"][2] > 0]
    m["innov_median_m"] = float(np.median(innov)) if innov else np.nan
    m["innov_p95_m"] = float(np.percentile(innov, 95)) if innov else np.nan

    # second difference centred on frames that got an update; coasting frames are a straight
    # line by construction (zero second difference) and would hide the jitter
    states = np.array([r["state"] for r in records])
    acc = [np.linalg.norm(states[i + 1] - 2 * states[i] + states[i - 1])
           for i in range(1, n - 1) if status[i] in UPDATED and initialised(records[i - 1])]
    m["jitter_mm"] = float(np.median(acc)) * 1000 if acc else np.nan

    if reference is not None:
        both = [(r, q) for r, q in zip(records, reference) if initialised(r) and initialised(q)]
        m["dist_to_bgsub_m"] = (float(np.mean([np.linalg.norm(np.subtract(r["state"], q["state"]))
                                               for r, q in both])) if both else np.nan)
        boxes = [(r["box"], q["box"]) for r, q in zip(records, reference)
                 if r["box"] is not None and q["box"] is not None]
        m["iou_vs_bgsub"] = float(np.mean([iou(a, b) for a, b in boxes])) if boxes else np.nan
    return m


def save_records(path, records):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "status", "box_x", "box_y", "box_w", "box_h",
                    "meas_X", "meas_Y", "meas_Z", "pred_X", "pred_Y", "pred_Z", "X", "Y", "Z"])
        for r in records:
            w.writerow([r["frame"], r["status"], *(r["box"] or [""] * 4),
                        *(r["meas"] or [""] * 3), *r["pred"], *r["state"]])


def load_records(path):
    """Inverse of save_records, so plots can be redrawn without rerunning the tracker."""
    num = lambda r, keys: tuple(float(r[k]) for k in keys) if r[keys[0]] != "" else None
    with open(path) as f:
        return [{"frame": int(r["frame"]), "status": r["status"],
                 "box": tuple(int(v) for v in num(r, ["box_x", "box_y", "box_w", "box_h"]))
                        if r["box_x"] != "" else None,
                 "meas": num(r, ["meas_X", "meas_Y", "meas_Z"]),
                 "pred": num(r, ["pred_X", "pred_Y", "pred_Z"]),
                 "state": num(r, ["X", "Y", "Z"])} for r in csv.DictReader(f)]


def _style(ax, title, fontsize=10):
    ax.set_title(title, fontsize=fontsize, loc="left")
    ax.set_xlabel("X, lateral (m)", fontsize=fontsize - 1)
    ax.set_ylabel("Z, depth (m)", fontsize=fontsize - 1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9c9c9c")
    ax.tick_params(colors="#555555", labelsize=fontsize - 2)


def plot_trajectories(results, datasets, out_path, detectors, layout=(2, 2), figsize=(7.2, 6.4), fontsize=10):
    """Top-down (X, Z) view of the Kalman track, one panel per sequence. With one detector, the
    raw measurements are shown as grey dots so the smoothing and the occlusion coasting are visible.
    The track is cut at the last update: after the robot leaves the view the filter only
    extrapolates, which is not a position estimate. Saves out_path.png and out_path.pdf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(*layout, figsize=figsize, constrained_layout=True, squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        name = os.path.basename(ds)
        for det in detectors:
            recs = results.get((ds, det))
            if recs is None:
                continue
            last = max((i for i, r in enumerate(recs) if r["status"] in UPDATED), default=-1)
            recs = recs[:last + 1]
            if len(detectors) == 1:
                meas = np.array([r["meas"] for r in recs if r["status"] == "full"])
                if len(meas):
                    ax.scatter(meas[:, 0], meas[:, 2], s=6, color="#b5b5b5", lw=0, label="measurement", zorder=1)
                coast = np.array([r["state"] for r in recs if initialised(r) and r["status"] not in UPDATED])
                if len(coast):
                    ax.scatter(coast[:, 0], coast[:, 2], s=10, facecolor="none",
                               edgecolor="#333333", lw=0.8, label="no update (coasting)", zorder=3)
            track = np.array([r["state"] for r in recs if initialised(r)])
            if len(track):
                ax.plot(track[:, 0], track[:, 2], color=COLORS[det], lw=2 if len(detectors) == 1 else 1.5,
                        label=f"Kalman, {det}", zorder=3 if det == "bgsub" else 2)
                ax.plot(track[0, 0], track[0, 2], marker=MARKERS[det], ms=8, color=COLORS[det],
                        mec="white", mew=2, zorder=4)
        _style(ax, name, fontsize)
    entries = {}                                   # every series from every panel, once
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(l, h)
    fig.legend(list(entries.values()), list(entries), loc="outside lower center", ncol=3, frameon=False, fontsize=fontsize - 2)
    fig.savefig(f"{out_path}.png", dpi=200)
    fig.savefig(f"{out_path}.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    p.add_argument("--out", default="results")
    p.add_argument("--background", choices=["median", "first"], default="median",
                   help="background for the subtraction detectors: median over the sequence, or the first frame")
    p.add_argument("--num-disparities", type=int, default=128, help="SGBM search range (multiple of 16)")
    p.add_argument("--plot-only", action="store_true", help="redraw the plots from the CSVs in --out")
    p.add_argument("--jobs", type=int, default=min(12, os.cpu_count()))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.plot_only:
        results = {(ds, det): load_records(f"{args.out}/{os.path.basename(ds)}_{det}.csv")
                   for ds in args.datasets for det in args.detectors}
        make_plots(results, args)
        return

    jobs = [(ds, det) for ds in args.datasets for det in args.detectors]
    results, seconds = {}, {}
    with Pool(args.jobs) as pool:
        for ds, det, recs, sec in pool.imap_unordered(_job, [(ds, det, args.num_disparities, args.background) for ds, det in jobs]):
            results[(ds, det)], seconds[(ds, det)] = recs, sec
            save_records(f"{args.out}/{os.path.basename(ds)}_{det}.csv", recs)
            print(f"done {ds} {det}: {len(recs)} frames in {sec:.0f} s")

    rows = []
    for ds, det in jobs:
        ref = results.get((ds, "bgsub")) if det != "bgsub" else None
        rows.append({"sequence": os.path.basename(ds), "detector": det,
                     **metrics(results[(ds, det)], seconds[(ds, det)], ref)})

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{args.out}/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    shown = ["sequence", "detector", "detection_rate", "update_rate", "first_update", "longest_coast",
             "innov_median_m", "innov_p95_m", "jitter_mm", "dist_to_bgsub_m", "iou_vs_bgsub", "fps"]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    table = ["| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    table += ["| " + " | ".join(fmt(r.get(k, "")) for k in shown) + " |" for r in rows]
    with open(f"{args.out}/summary.md", "w") as f:
        f.write("\n".join(table) + "\n")
    print("\n".join(table))

    make_plots(results, args)


def make_plots(results, args):
    if "bgsub" in args.detectors:
        plot_trajectories(results, args.datasets, f"{args.out}/trajectories_bgsub", ["bgsub"])
    if len(args.detectors) > 1:
        plot_trajectories(results, args.datasets, f"{args.out}/trajectories_compare", args.detectors)
        # single-column version for the report: the straight and the loop sequence side by side
        pair = [ds for ds in args.datasets if os.path.basename(ds) in ("1_no_obstacle", "4_circle")]
        if len(pair) == 2:
            plot_trajectories(results, pair, f"{args.out}/trajectories_compare_pair", args.detectors,
                              layout=(1, 2), figsize=(3.4, 2.6), fontsize=7)


if __name__ == "__main__":
    main()
