#!/usr/bin/env python3
"""
Read-only monitor for DeepCFR training.

Displays training progress, LBR exploitability lower-bound
estimates, cumulative node counts and other diagnostics.

Normal usage:
    cd ~/five-card-stud-deepcfr
    source .venv/bin/activate
    python training/monitor_training.py

Specific run:
    python training/monitor_training.py \
        --run-dir runs/<run_directory>

Headless mode:
    python training/monitor_training.py --no-gui

The monitor does not modify the training algorithm or model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--runs-root", type=str, default="runs")
    parser.add_argument("--refresh", type=float, default=30.0)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def latest_run(root: Path) -> Path:
    patterns = [
        "deepcfr_final_72h_*",
        "deepcfr_3d_12hstyle_*",  # historical archived naming
        "deepcfr_3d_dense_lbr_*",
        "deepcfr_3d_*",
    ]
    candidates = []
    for pattern in patterns:
        candidates.extend([p for p in root.glob(pattern) if p.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No matching DeepCFR run directories found under {root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, on_bad_lines="skip")
    except Exception:
        return pd.DataFrame()


def safe_read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def select_convergence_lbr(df: pd.DataFrame) -> pd.DataFrame:
    """Return one comparable start_round=0 convergence series.

    Includes:
      * t=0 untrained baseline,
      * periodic start_round=0 checkpoints,
      * final start_round=0 evaluation.

    The final start_round=2 robustness row is deliberately excluded so two
    different evaluator variants are never mixed into one convergence curve.
    """
    if df.empty:
        return df

    out = df.copy()

    if "start_round" in out.columns:
        sr = numeric(out["start_round"])
        out = out[sr == 0]

    if "kind" in out.columns:
        out = out[out["kind"].isin(["baseline", "periodic", "final"])]

    sort_col = "iteration" if "iteration" in out.columns else "active_training_hours"
    out = out.sort_values(sort_col)

    # If two rows ever land on the same iteration, prefer final > periodic > baseline.
    if "iteration" in out.columns and "kind" in out.columns:
        priority = {"baseline": 0, "periodic": 1, "final": 2}
        out = out.assign(_priority=out["kind"].map(priority).fillna(-1))
        out = (
            out.sort_values(["iteration", "_priority"])
            .drop_duplicates(subset=["iteration"], keep="last")
            .drop(columns=["_priority"])
        )

    return out.sort_values(sort_col)


def setup_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.clear()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def waiting(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _errorbar(ax, x, y, low, high, annotate_hours=None):
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    low = low[mask] if low is not None else None
    high = high[mask] if high is not None else None
    if annotate_hours is not None:
        annotate_hours = annotate_hours[mask]

    if len(x) == 0:
        waiting(ax, "Waiting for valid data...")
        return

    if low is not None and high is not None and np.all(np.isfinite(low)) and np.all(np.isfinite(high)):
        yerr = np.vstack((np.maximum(0.0, y - low), np.maximum(0.0, high - y)))
        ax.errorbar(x, y, yerr=yerr, marker="o", capsize=4)
    else:
        ax.plot(x, y, marker="o")

    if annotate_hours is not None:
        for xi, yi, hour in zip(x, y, annotate_hours):
            if np.isfinite(hour):
                ax.annotate(f"{hour:.1f}h", (xi, yi), xytext=(5, 5), textcoords="offset points", fontsize=8)


def draw_lbr_vs_iteration(ax, lbr: pd.DataFrame) -> None:
    setup_axis(ax, "LBR exploitability lower-bound vs DeepCFR iteration",
               "DeepCFR iteration", "LBR exploitability LB (chips/hand; lower is better)")
    required = {"iteration", "lbr_exploitability_lb", "lbr_exploitability_ci_low", "lbr_exploitability_ci_high"}
    if lbr.empty or not required.issubset(lbr.columns):
        waiting(ax, "Waiting for first LBR milestone...")
        return
    _errorbar(
        ax,
        numeric(lbr["iteration"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_lb"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_ci_low"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_ci_high"]).to_numpy(float),
        annotate_hours=numeric(lbr["active_training_hours"]).to_numpy(float) if "active_training_hours" in lbr.columns else None,
    )


def draw_lbr_vs_hours(ax, lbr: pd.DataFrame) -> None:
    setup_axis(ax, "LBR exploitability lower-bound vs active training time",
               "Active DeepCFR training time (hours)", "LBR exploitability LB (chips/hand; lower is better)")
    required = {"active_training_hours", "lbr_exploitability_lb", "lbr_exploitability_ci_low", "lbr_exploitability_ci_high"}
    if lbr.empty or not required.issubset(lbr.columns):
        waiting(ax, "Waiting for first LBR milestone...")
        return
    _errorbar(
        ax,
        numeric(lbr["active_training_hours"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_lb"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_ci_low"]).to_numpy(float),
        numeric(lbr["lbr_exploitability_ci_high"]).to_numpy(float),
    )


def draw_lbr_vs_nodes(ax, train: pd.DataFrame, lbr: pd.DataFrame) -> None:
    setup_axis(ax, "LBR exploitability lower-bound vs cumulative nodes touched",
               "Cumulative DeepCFR nodes visited (billions)",
               "LBR exploitability LB (chips/hand; lower is better)")
    req_t = {"iteration", "nodes_visited_cumulative"}
    req_l = {"iteration", "lbr_exploitability_lb", "lbr_exploitability_ci_low", "lbr_exploitability_ci_high"}
    if train.empty or lbr.empty or not req_t.issubset(train.columns) or not req_l.issubset(lbr.columns):
        waiting(ax, "Waiting for both node and LBR data...")
        return

    t = train[["iteration", "nodes_visited_cumulative"]].copy()
    t["iteration"] = numeric(t["iteration"])
    t["nodes_visited_cumulative"] = numeric(t["nodes_visited_cumulative"])
    t = t.dropna().sort_values("iteration").drop_duplicates("iteration", keep="last")

    # The t=0 LBR baseline is measured before any traversal, so map it to
    # exactly zero touched nodes. This makes the node-effort graph start at 0.
    if not (t["iteration"] == 0).any():
        t = pd.concat(
            [pd.DataFrame({"iteration": [0.0], "nodes_visited_cumulative": [0.0]}), t],
            ignore_index=True,
        ).sort_values("iteration")

    l = lbr[[c for c in lbr.columns if c in {
        "iteration", "lbr_exploitability_lb", "lbr_exploitability_ci_low",
        "lbr_exploitability_ci_high", "active_training_hours"
    }]].copy()
    l["iteration"] = numeric(l["iteration"])
    for c in ["lbr_exploitability_lb", "lbr_exploitability_ci_low", "lbr_exploitability_ci_high", "active_training_hours"]:
        if c in l.columns:
            l[c] = numeric(l[c])
    l = l.dropna(subset=["iteration", "lbr_exploitability_lb"]).sort_values("iteration")
    if t.empty or l.empty:
        waiting(ax, "Waiting for valid node/LBR data...")
        return

    merged = pd.merge(l, t, on="iteration", how="inner")
    if merged.empty:
        waiting(ax, "No matching iterations between node and LBR data yet...")
        return

    x = merged["nodes_visited_cumulative"].to_numpy(float) / 1e9
    y = merged["lbr_exploitability_lb"].to_numpy(float)
    low = merged["lbr_exploitability_ci_low"].to_numpy(float)
    high = merged["lbr_exploitability_ci_high"].to_numpy(float)
    hours = merged["active_training_hours"].to_numpy(float) if "active_training_hours" in merged.columns else None

    _errorbar(ax, x, y, low, high, annotate_hours=hours)


def draw_training_progress(ax, train: pd.DataFrame) -> None:
    setup_axis(ax, "DeepCFR iterations vs active training time",
               "Active DeepCFR training time (hours)", "Completed CFR iterations")
    req = {"active_training_hours", "iteration"}
    if train.empty or not req.issubset(train.columns):
        waiting(ax, "Waiting for training data...")
        return
    x = numeric(train["active_training_hours"]).to_numpy(float)
    y = numeric(train["iteration"]).to_numpy(float)
    mask = np.isfinite(x) & np.isfinite(y)
    ax.plot(x[mask], y[mask])


def draw_nodes(ax, train: pd.DataFrame) -> None:
    setup_axis(ax, "Cumulative DeepCFR game-tree node visits",
               "DeepCFR iteration", "Visited traversal nodes")
    req = {"iteration", "nodes_visited_cumulative"}
    if train.empty or not req.issubset(train.columns):
        waiting(ax, "Waiting for node-counter data...")
        return
    x = numeric(train["iteration"]).to_numpy(float)
    y = numeric(train["nodes_visited_cumulative"]).to_numpy(float)
    mask = np.isfinite(x) & np.isfinite(y)
    ax.plot(x[mask], y[mask])


def draw_throughput(ax, train: pd.DataFrame) -> None:
    setup_axis(ax, "Traversal throughput", "DeepCFR iteration", "Visited nodes / traversal-collection second")
    req = {"iteration", "nodes_per_collection_second"}
    if train.empty or not req.issubset(train.columns):
        waiting(ax, "Waiting for throughput data...")
        return
    x = numeric(train["iteration"]).to_numpy(float)
    y = numeric(train["nodes_per_collection_second"]).to_numpy(float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) == 0:
        waiting(ax, "Waiting for valid throughput data...")
        return
    ax.plot(x, y, alpha=0.40, label="per iteration")
    if len(y) >= 5:
        window = max(3, min(25, len(y) // 20))
        smooth = pd.Series(y).rolling(window, center=True, min_periods=1).median().to_numpy()
        ax.plot(x, smooth, linewidth=2.0, label=f"rolling median ({window})")
        ax.legend()


def draw_loss(ax, train: pd.DataFrame) -> None:
    setup_axis(ax, "Normalized weighted advantage loss (diagnostic only)",
               "DeepCFR iteration", "weighted advantage loss / iteration")
    req = {"iteration", "normalized_adv_loss_p0", "normalized_adv_loss_p1"}
    if train.empty or not req.issubset(train.columns):
        waiting(ax, "Waiting for advantage-loss data...")
        return
    x = numeric(train["iteration"]).to_numpy(float)
    y0 = numeric(train["normalized_adv_loss_p0"]).to_numpy(float)
    y1 = numeric(train["normalized_adv_loss_p1"]).to_numpy(float)
    mask0 = np.isfinite(x) & np.isfinite(y0) & (y0 > 0)
    mask1 = np.isfinite(x) & np.isfinite(y1) & (y1 > 0)
    ax.plot(x[mask0], y0[mask0], label="Player 0")
    ax.plot(x[mask1], y1[mask1], label="Player 1")
    if mask0.any() or mask1.any():
        ax.set_yscale("log")
        ax.legend()


def save_figure(fig, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def latest_status(train: pd.DataFrame, lbr: pd.DataFrame) -> dict:
    status = {}
    if not train.empty:
        last = train.iloc[-1]
        for key in ("iteration", "active_training_hours", "nodes_visited_cumulative", "nodes_per_collection_second"):
            if key in train.columns:
                status[key] = last.get(key)
    if not lbr.empty:
        last = lbr.iloc[-1]
        for key in ("lbr_exploitability_lb", "lbr_exploitability_ci_low", "lbr_exploitability_ci_high"):
            if key in lbr.columns:
                status[key] = last.get(key)
    return status


def print_status(train: pd.DataFrame, lbr: pd.DataFrame, last_printed_iteration):
    status = latest_status(train, lbr)
    if "iteration" not in status:
        return last_printed_iteration
    try:
        iteration = int(float(status["iteration"]))
    except Exception:
        return last_printed_iteration
    if iteration == last_printed_iteration:
        return last_printed_iteration
    line = f"[LIVE] iter={iteration:5d} "
    if "active_training_hours" in status:
        try:
            line += f"train={float(status['active_training_hours']):7.2f} h "
        except Exception:
            pass
    if "nodes_visited_cumulative" in status:
        try:
            line += f"nodes={int(float(status['nodes_visited_cumulative'])):,} "
        except Exception:
            pass
    if "nodes_per_collection_second" in status:
        try:
            line += f"speed={float(status['nodes_per_collection_second']):,.0f} nodes/s "
        except Exception:
            pass
    if "lbr_exploitability_lb" in status:
        try:
            line += f"LBR-LB={float(status['lbr_exploitability_lb']):.4f}"
        except Exception:
            pass
    print(line, flush=True)
    return iteration


def main():
    args = parse_args()
    if args.refresh < 2:
        raise ValueError("--refresh must be >= 2 seconds")

    root = Path(args.runs_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else latest_run(root)

    train_path = run_dir / "train_metrics.csv"
    lbr_path = run_dir / "lbr_curve.csv"
    summary_path = run_dir / "summary.json"
    output_dir = run_dir / "live_plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_gui:
        plt.ion()

    plot_specs = [
        ("LBR vs iteration", "lbr", draw_lbr_vs_iteration, "01_lbr_vs_iteration.png"),
        ("LBR vs hours", "lbr", draw_lbr_vs_hours, "02_lbr_vs_training_hours.png"),
        ("LBR vs nodes", "both", draw_lbr_vs_nodes, "03_lbr_vs_nodes_touched.png"),
        ("Iterations vs hours", "train", draw_training_progress, "04_iterations_vs_training_hours.png"),
        ("Cumulative nodes", "train", draw_nodes, "05_cumulative_nodes.png"),
        ("Traversal throughput", "train", draw_throughput, "06_nodes_per_second.png"),
        ("Advantage loss", "train", draw_loss, "07_normalized_advantage_loss.png"),
    ]

    figures = []
    for window_title, _, _, _ in plot_specs:
        fig, ax = plt.subplots(figsize=(9.5, 5.6))
        try:
            fig.canvas.manager.set_window_title(window_title)
        except Exception:
            pass
        figures.append((fig, ax))

    print("=" * 100)
    print("DEEPCFR LIVE MONITOR (+ LBR VS NODES)")
    print("=" * 100)
    print("Monitoring:", run_dir)
    print("Training CSV:", train_path)
    print("LBR CSV:", lbr_path)
    print("Refresh:", args.refresh, "seconds")
    print("PNG output:", output_dir)
    print()
    print("Primary graph:   LBR exploitability LB vs DeepCFR iteration")
    print("Secondary graph: LBR exploitability LB vs active training hours")
    print("Extra graph:     LBR exploitability LB vs cumulative nodes touched")
    print()
    print("Ctrl+C stops ONLY this monitor. The DeepCFR training process is unaffected.")
    print("=" * 100, flush=True)

    last_printed_iteration = None
    try:
        while True:
            train = safe_read_csv(train_path)
            lbr = select_convergence_lbr(safe_read_csv(lbr_path))

            for (fig, ax), (_, source_kind, draw_fn, filename) in zip(figures, plot_specs):
                if source_kind == "train":
                    draw_fn(ax, train)
                elif source_kind == "lbr":
                    draw_fn(ax, lbr)
                else:
                    draw_fn(ax, train, lbr)
                save_figure(fig, output_dir / filename, args.dpi)

            if not args.no_gui:
                plt.pause(0.05)

            last_printed_iteration = print_status(train, lbr, last_printed_iteration)

            _ = safe_read_json(summary_path)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print("\nLive monitor stopped. Training was not touched.", flush=True)


if __name__ == "__main__":
    main()
