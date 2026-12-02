#!/usr/bin/env python3
"""Plot DeepCFR vs Hybrid behavior from evaluation.behavior_analysis outputs.

Usage:
  python evaluation/plot_behavior_comparison.py \
      --deepcfr results/blueprint_vs_hybrid_final/behavior_deepcfr \
      --hybrid results/blueprint_vs_hybrid_final/behavior_hybrid \
      --output results/blueprint_vs_hybrid_final/behavior_comparison

Inputs from each directory:
  actions_by_round.csv  (always produced by evaluation.behavior_analysis)
  equity_bin_policy.csv (produced only with --equity-sample or --equity-all)

This script does not rerun poker simulations or calculate equity; it visualizes
only the available data. The two analyses should use the same experiment and
identical equity settings for a fair comparison.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACTION_FIELDS = [
    ("fold_percent_all", "Nomest kārtis"),
    ("check_percent_all", "Neveikt likmi"),
    ("call_percent_all", "Atbalstīt likmi"),
    ("raise_percent_all", "Paaugstināt likmi"),
]
BINS = ["00-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
AGENTS = [("DeepCFR", "deepcfr"), ("Hybrid", "hybrid")]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Trūkst fails: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_num(row: dict[str, str], key: str) -> float:
    s = row.get(key)
    if s is None or s.strip() in ("", "None"):
        return 0.0
    return float(s)


def plot_actions(deep_dir: Path, hybrid_dir: Path, output: Path) -> None:
    data: dict[str, dict[int, dict[str, str]]] = {}
    for name, folder in [("DeepCFR", deep_dir), ("Hybrid", hybrid_dir)]:
        rows = read_rows(folder / "actions_by_round.csv")
        indexed = {int(r["round"]): r for r in rows}
        if sorted(indexed) != [1, 2, 3, 4]:
            raise ValueError(f"{name}: expected 4 rounds in actions_by_round.csv")
        data[name] = indexed

    x = np.array([0, 1, 2.55, 3.55, 5.10, 6.10, 7.65, 8.65])
    labels = ["DeepCFR", "Hybrid"] * 4
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    base = np.zeros(len(x))
    for key, label in ACTION_FIELDS:
        values = np.array([
            parse_num(data[labels[i]][int(i // 2 + 1)], key)
            for i in range(len(x))
        ])
        ax.bar(x, values, width=0.90, bottom=base, label=label)
        base += values

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.75, 9.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Izvēlēto darbību īpatsvars (% no lēmumiem)")
    ax.set_xlabel("Likmju raunds un aģents", labelpad=32)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    for idx in range(4):
        middle = (x[2 * idx] + x[2 * idx + 1]) / 2
        ax.text(middle, -0.14, f"R{idx + 1}", ha="center", va="top",
                fontweight="bold", transform=ax.get_xaxis_transform())
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    out = output / "deepcfr_vs_hybrid_actions_by_round.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saglabāts: {out}")


def plot_equity(deep_dir: Path, hybrid_dir: Path, output: Path) -> None:
    files = [deep_dir / "equity_bin_policy.csv", hybrid_dir / "equity_bin_policy.csv"]
    if not all(p.is_file() for p in files):
        missing = [str(p) for p in files if not p.is_file()]
        print("Equity grafiki netiks veidoti: trūkst 'equity_bin_policy.csv'.")
        print("Vispirms palaid behavior_analysis abiem aģentiem ar "
              "--equity-sample N vai --equity-all.")
        for m in missing:
            print("  Trūkst:", m)
        return

    datasets: dict[str, dict[tuple[int, str], dict[str, str]]] = {}
    for name, folder in [("DeepCFR", deep_dir), ("Hybrid", hybrid_dir)]:
        rows = read_rows(folder / "equity_bin_policy.csv")
        datasets[name] = {
            (int(r["round"]), r["equity_bin"]): r
            for r in rows
        }

    for r in (3, 4):
        # Only report observed bins. Missing observed bins remain blank rather
        # than silently misrepresenting them as 0% raises.
        x = np.arange(len(BINS), dtype=float)
        width = 0.38
        fig, ax = plt.subplots(figsize=(10.4, 5.0))
        for name, shift in [("DeepCFR", -width / 2), ("Hybrid", width / 2)]:
            y: list[float] = []
            for bin_name in BINS:
                row = datasets[name].get((r, bin_name))
                if row is None or parse_num(row, "raise_legal_n") == 0:
                    y.append(float("nan"))
                else:
                    y.append(parse_num(row, "raise_percent_when_legal"))
            bars = ax.bar(x + shift, y, width=width, label=name)
            for bar, value in zip(bars, y):
                if np.isfinite(value):
                    ax.annotate(f"{value:.1f}%",
                                (bar.get_x() + bar.get_width() / 2, value),
                                xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("00-", "0-") for b in BINS])
        ax.set_ylabel("Likmes paaugstināšanas biežums (% no iespējām)")
        ax.set_xlabel("Uzvaras varbūtības novērtējuma intervāls")
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False, ncol=2)
        fig.tight_layout()
        out = output / f"deepcfr_vs_hybrid_raise_equity_R{r}.png"
        fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"Saglabāts: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="DeepCFR vs Hybrid salīdzinājuma grafiki")
    p.add_argument("--deepcfr", type=Path, required=True,
                   help="DeepCFR behavior_analysis rezultātu mape")
    p.add_argument("--hybrid", type=Path, required=True,
                   help="Hybrid behavior_analysis rezultātu mape")
    p.add_argument("--output", type=Path, required=True,
                   help="Mape grafikiem")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_actions(args.deepcfr, args.hybrid, args.output)
    plot_equity(args.deepcfr, args.hybrid, args.output)


if __name__ == "__main__":
    main()
