#!/usr/bin/env python3
"""CLI evaluator for the C++/PyTorch Five-Card Stud Local Best Response."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyspiel

from open_spiel.python.algorithms import five_card_stud_lbr as lbr


DEFAULT_GAME = (
    "five_card_stud("
    "players=2,"
    "ante=1,"
    "first_bet=2,"
    "second_bet=4,"
    "starting_stack=100,"
    "max_raises=3)"
)


_WORKER_GAME = None
_WORKER_POLICY = None
_WORKER_CORE = None


def now_str():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def build_policy(game, policy_mode, checkpoint, device):
    if policy_mode == "uniform":
        return lbr.UniformPolicyAdapter(game)
    return lbr.DeepCFRPolicyAdapter.from_checkpoint(
        game=game,
        checkpoint_path=checkpoint,
        device=device,
    )


def _worker_init(
    game_name,
    policy_mode,
    checkpoint,
    device,
    eval_cfg_dict,
):
    global _WORKER_GAME, _WORKER_POLICY, _WORKER_CORE

    _WORKER_GAME = pyspiel.load_game(game_name)
    _WORKER_POLICY = build_policy(
        _WORKER_GAME, policy_mode, checkpoint, device
    )
    cfg = lbr.EvaluationConfig(**eval_cfg_dict)
    _WORKER_CORE = lbr.make_cpp_core(cfg)


def _worker_one(task):
    idx, seed = task

    p0_return, p0_diag = lbr.play_lbr_hand(
        _WORKER_GAME, _WORKER_POLICY, 0, _WORKER_CORE, seed
    )
    p1_return, p1_diag = lbr.play_lbr_hand(
        _WORKER_GAME, _WORKER_POLICY, 1, _WORKER_CORE, seed
    )
    self_p0, self_p1 = lbr.play_selfplay_hand(
        _WORKER_GAME, _WORKER_POLICY, seed
    )

    return {
        "index": idx,
        "seed": int(seed),
        "lbr_p0_return": float(p0_return),
        "lbr_p1_return": float(p1_return),
        "selfplay_p0_return": float(self_p0),
        "selfplay_p1_return": float(self_p1),
        "p0_diag": p0_diag.to_dict(),
        "p1_diag": p1_diag.to_dict(),
    }


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--game", default=DEFAULT_GAME)

    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--checkpoint", type=str)
    policy.add_argument("--uniform-policy", action="store_true")

    p.add_argument("--hands-per-seat", type=int, default=1000)
    p.add_argument("--rollouts", type=int, default=4096)
    p.add_argument("--exact-cap", type=int, default=100000)
    p.add_argument("--start-round", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--range-epsilon", type=float, default=1e-12)

    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def aggregate_diag(rows, key):
    lbr_actions = np.zeros(3, dtype=np.int64)
    opp_actions = np.zeros(3, dtype=np.int64)
    fallbacks = updates = decisions = 0

    for row in rows:
        d = row[key]
        lbr_actions += np.asarray(d["lbr_actions"], dtype=np.int64)
        opp_actions += np.asarray(d["opponent_actions"], dtype=np.int64)
        fallbacks += int(d["bayes_fallbacks"])
        updates += int(d["bayes_updates"])
        decisions += int(d["lbr_decisions"])

    return {
        "lbr_action_counts": lbr_actions.tolist(),
        "opponent_action_counts": opp_actions.tolist(),
        "bayes_fallbacks": int(fallbacks),
        "bayes_updates": int(updates),
        "fallback_rate": float(fallbacks / updates) if updates else 0.0,
        "lbr_decisions": int(decisions),
    }


def main():
    args = parse_args()

    if args.hands_per_seat <= 0:
        raise ValueError("--hands-per-seat must be > 0")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")

    policy_mode = "uniform" if args.uniform_policy else "deepcfr"
    checkpoint = None if args.uniform_policy else str(Path(args.checkpoint).resolve())

    # Multiple CUDA contexts are wasteful for this tiny 64x64x64 policy
    # network. With multiple worker processes the LBR bottleneck is C++ rollout,
    # so CPU inference is normally faster overall and uses all cores cleanly.
    effective_device = args.device
    if args.workers > 1 and args.device.startswith("cuda"):
        effective_device = "cpu"
        print(
            f"[info] workers={args.workers}: using CPU policy inference in each "
            "worker instead of creating multiple CUDA contexts."
        )

    eval_cfg = lbr.EvaluationConfig(
        rollout_samples=args.rollouts,
        exact_enumeration_cap=args.exact_cap,
        start_round=args.start_round,
        range_epsilon=args.range_epsilon,
    )

    out_dir = Path(
        args.output_dir
        or f"runs/lbr_eval_{now_str()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(
        0, np.iinfo(np.int64).max,
        size=args.hands_per_seat,
        dtype=np.int64,
    )
    tasks = [(i, int(seed)) for i, seed in enumerate(seeds)]

    rows = [None] * args.hands_per_seat

    initargs = (
        args.game,
        policy_mode,
        checkpoint,
        effective_device,
        asdict(eval_cfg),
    )

    print("=" * 100)
    print("FIVE-CARD STUD LOCAL BEST RESPONSE EVALUATION")
    print("=" * 100)
    print("Game:", args.game)
    print("Policy:", policy_mode)
    if checkpoint:
        print("Checkpoint:", checkpoint)
    print("Hands per LBR seat:", args.hands_per_seat)
    print("Rollouts:", args.rollouts)
    print("Exact enumeration cap:", args.exact_cap)
    print("LBR start round:", args.start_round)
    print("Workers:", args.workers)
    print("Policy device:", effective_device)
    print("Output:", out_dir)
    print()

    if args.workers == 1:
        _worker_init(*initargs)
        for n, task in enumerate(tasks, start=1):
            row = _worker_one(task)
            rows[row["index"]] = row
            if n % max(1, min(100, args.hands_per_seat // 10 or 1)) == 0:
                print(f"[progress] {n}/{args.hands_per_seat}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=initargs,
        ) as pool:
            for n, row in enumerate(
                pool.imap_unordered(_worker_one, tasks, chunksize=1),
                start=1,
            ):
                rows[row["index"]] = row
                if n % max(1, min(100, args.hands_per_seat // 10 or 1)) == 0:
                    print(f"[progress] {n}/{args.hands_per_seat}", flush=True)

    lbr_p0 = np.asarray([r["lbr_p0_return"] for r in rows], dtype=np.float64)
    lbr_p1 = np.asarray([r["lbr_p1_return"] for r in rows], dtype=np.float64)
    self_p0 = np.asarray([r["selfplay_p0_return"] for r in rows], dtype=np.float64)
    self_p1 = np.asarray([r["selfplay_p1_return"] for r in rows], dtype=np.float64)

    delta0 = lbr_p0 - self_p0
    delta1 = lbr_p1 - self_p1

    results = {
        "config": {
            "game": args.game,
            "policy_mode": policy_mode,
            "checkpoint": checkpoint,
            "hands_per_seat": args.hands_per_seat,
            "workers": args.workers,
            "device": effective_device,
            "seed": args.seed,
            **asdict(eval_cfg),
        },
        "lbr_as_p0": lbr.summarize_samples(lbr_p0),
        "lbr_as_p1": lbr.summarize_samples(lbr_p1),
        "selfplay_p0": lbr.summarize_samples(self_p0),
        "selfplay_p1": lbr.summarize_samples(self_p1),
        "improvement_p0": lbr.summarize_samples(delta0),
        "improvement_p1": lbr.summarize_samples(delta1),
        "lower_bound": lbr.bootstrap_lbr_lower_bound(
            delta0,
            delta1,
            num_bootstrap=args.bootstrap,
            seed=args.seed + 900001,
        ),
        "diagnostics_p0": aggregate_diag(rows, "p0_diag"),
        "diagnostics_p1": aggregate_diag(rows, "p1_diag"),
    }

    with open(out_dir / "lbr_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(
        out_dir / "lbr_samples.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "seed",
                "lbr_p0_return",
                "lbr_p1_return",
                "selfplay_p0_return",
                "selfplay_p1_return",
                "delta_p0",
                "delta_p1",
            ],
        )
        writer.writeheader()
        for r, d0, d1 in zip(rows, delta0, delta1):
            writer.writerow(
                {
                    "index": r["index"],
                    "seed": r["seed"],
                    "lbr_p0_return": r["lbr_p0_return"],
                    "lbr_p1_return": r["lbr_p1_return"],
                    "selfplay_p0_return": r["selfplay_p0_return"],
                    "selfplay_p1_return": r["selfplay_p1_return"],
                    "delta_p0": float(d0),
                    "delta_p1": float(d1),
                }
            )

    def print_stat(label, d):
        print(
            f"{label:<22} mean={d['mean']:+.6f} | "
            f"95% CI=[{d['ci95_low']:+.6f}, {d['ci95_high']:+.6f}] | "
            f"std={d['std']:.6f}"
        )

    print()
    print("=" * 100)
    print("RESULTS")
    print("=" * 100)
    print_stat("LBR as P0", results["lbr_as_p0"])
    print_stat("LBR as P1", results["lbr_as_p1"])
    print_stat("Self-play P0", results["selfplay_p0"])
    print_stat("Self-play P1", results["selfplay_p1"])
    print_stat("Improvement P0", results["improvement_p0"])
    print_stat("Improvement P1", results["improvement_p1"])

    lb = results["lower_bound"]
    print()
    print(
        "LBR-NashConv lower-bound estimate: "
        f"{lb['lbr_nashconv_lower_bound']:+.6f} chips/hand"
    )
    print(
        "LBR-exploitability lower-bound estimate: "
        f"{lb['lbr_exploitability_lower_bound']:+.6f} chips/hand"
    )
    print(
        "Bootstrap 95% CI (LBR exploitability LB estimator): "
        f"[{lb['exploitability_ci95_low']:+.6f}, "
        f"{lb['exploitability_ci95_high']:+.6f}]"
    )
    print()
    print("Saved:", out_dir / "lbr_results.json")
    print("Saved:", out_dir / "lbr_samples.csv")
    print("=" * 100)


if __name__ == "__main__":
    main()
