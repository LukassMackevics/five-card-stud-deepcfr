from __future__ import annotations

"""Held-out DeepCFR vs Hybrid comparison on the same paired deals."""

import argparse
import json
import random
from pathlib import Path

import pyspiel

from agents.common import stable_u64
from agents.deepcfr import DeepCFRAgent
from agents.hybrid import HybridDeepCFRAgent
from agents.online_refinement import OnlineRefinementConfig
from agents.opponents import PRIMARY_OPPONENTS, build_opponent
from evaluation import DEFAULT_GAME, EVALUATION_VERSION
from evaluation.experiment_io import (
    ensure_run_lock,
    prepare_output,
    read_csv_rows,
    sha256_file,
    source_hashes,
    write_json,
)
from evaluation.match_runner import CsvLogger, generate_deal, hand_to_row, pair_to_row, run_paired_deal
from evaluation.reporting import summarize_final_comparison, write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "deepcfr_final" / "final_policy.pt"
DEFAULT_EVAL_CONFIG = REPO_ROOT / "configs" / "evaluation.json"
DEFAULT_HYBRID_CONFIG = REPO_ROOT / "configs" / "hybrid.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "final_comparison"

PAIR_FIELDS = [
    "candidate", "opponent", "run", "pair", "pair_mean_utility",
    "hand0_utility", "hand1_utility", "deal_sha256",
]
HAND_FIELDS = [
    "candidate", "opponent", "run", "pair", "hand_variant", "candidate_seat",
    "return_candidate", "return_opponent", "terminal_reason", "deal_sha256", "actions",
]
DECISION_FIELDS = [
    "candidate", "opponent", "run", "pair", "hand_variant", "player", "role", "agent",
    "decision_index", "round", "pot", "legal_actions", "history", "observation", "action",
    "policy", "decision_seed", "action_uniform", "phase", "latency_ms", "estimated_equity",
    "info_json",
]


def load_hybrid_config(path: Path) -> tuple[OnlineRefinementConfig, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = OnlineRefinementConfig(
        range_strength=float(raw["range_strength"]),
        range_temperature=float(raw["range_temperature"]),
        action_floor=float(raw["action_floor"]),
        online_temperature=float(raw["online_temperature"]),
        lambda3=float(raw["lambda3"]),
        lambda4=float(raw["lambda4"]),
        mc_budget=int(raw["mc_budget"]),
    )
    return cfg, int(raw["workers"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--evaluation-config", type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--hybrid-config", type=Path, default=DEFAULT_HYBRID_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--pairs-per-run", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-decision-log", action="store_true")
    args = parser.parse_args()

    eval_config = json.loads(args.evaluation_config.read_text(encoding="utf-8"))
    protocol = eval_config["final_comparison"]
    runs = int(args.runs if args.runs is not None else protocol["runs"])
    pairs_per_run = int(
        args.pairs_per_run if args.pairs_per_run is not None else protocol["paired_deals_per_run"]
    )
    seed = int(args.seed if args.seed is not None else protocol["seed"])
    opponents = list(eval_config.get("primary_opponents", PRIMARY_OPPONENTS))
    equity_samples = int(eval_config.get("opponent_equity_samples", 256))
    hybrid_cfg, config_workers = load_hybrid_config(args.hybrid_config)
    workers = int(args.workers if args.workers is not None else config_workers)

    prepare_output(args.output, overwrite=args.overwrite, resume=args.resume)
    model_sha256 = sha256_file(args.model)
    hybrid_parameters = {**hybrid_cfg.__dict__, "workers": workers}
    critical_sources = [
        "agents/common.py",
        "agents/deepcfr.py",
        "agents/hybrid.py",
        "agents/online_refinement.py",
        "agents/opponents.py",
        "evaluation/match_runner.py",
        "evaluation/run_final_comparison.py",
    ]
    lock_spec = {
        "evaluation_version": EVALUATION_VERSION,
        "stage": "held_out_final_comparison",
        "game": DEFAULT_GAME,
        "candidates": ["DeepCFR", "HybridDeepCFR"],
        "opponents": opponents,
        "runs": runs,
        "paired_deals_per_run": pairs_per_run,
        "seed": seed,
        "model_sha256": model_sha256,
        "device": args.device,
        "hybrid": hybrid_parameters,
        "opponent_equity_samples": equity_samples,
        "decision_log": not args.no_decision_log,
        "source_hashes": source_hashes(REPO_ROOT, critical_sources),
    }
    ensure_run_lock(args.output, lock_spec)
    game = pyspiel.load_game(DEFAULT_GAME)
    blueprint = DeepCFRAgent(args.model, device=args.device)
    hybrid = HybridDeepCFRAgent(
        game_spec=DEFAULT_GAME,
        model_path=args.model,
        device=args.device,
        workers=workers,
        seed=seed,
        config=hybrid_cfg,
    )
    candidates = {
        "DeepCFR": blueprint,
        "HybridDeepCFR": hybrid,
    }
    opponent_agents = {
        name: build_opponent(name, monte_carlo_samples=equity_samples)
        for name in opponents
    }

    pair_path = args.output / "pairs.csv"
    hand_path = args.output / "hands.csv"
    decision_path = args.output / "decisions.csv"
    pair_logger = CsvLogger(pair_path, PAIR_FIELDS)
    hand_logger = CsvLogger(hand_path, HAND_FIELDS)
    decision_logger = None if args.no_decision_log else CsvLogger(decision_path, DECISION_FIELDS)

    existing = read_csv_rows(pair_path) if args.resume else []
    completed = {
        (row["candidate"], row["opponent"], int(row["run"]), int(row["pair"]))
        for row in existing
    }

    write_json(
        args.output / "experiment_config.json",
        {
            "evaluation_version": EVALUATION_VERSION,
            "stage": "held_out_final_comparison",
            "game": DEFAULT_GAME,
            "candidates": list(candidates),
            "opponents": opponents,
            "runs": runs,
            "paired_deals_per_run": pairs_per_run,
            "hands_per_candidate_opponent": runs * pairs_per_run * 2,
            "seed": seed,
            "model_sha256": model_sha256,
            "hybrid": hybrid_parameters,
            "opponent_equity_samples": equity_samples,
            "paired_seat_swap": True,
            "same_deal_for_both_candidates_and_all_opponents": True,
            "common_action_uniforms_by_role": True,
            "decision_log": not args.no_decision_log,
            "tuning_prohibited_on_this_dataset": True,
        },
    )

    total = runs * pairs_per_run * len(opponents) * len(candidates)
    done = len(completed)
    print(
        f"FINAL COMPARISON: candidates={list(candidates)} opponents={len(opponents)} "
        f"runs={runs} pairs/run={pairs_per_run} pair_jobs={total} remaining={total-done}",
        flush=True,
    )

    try:
        for run_index in range(runs):
            for pair_index in range(pairs_per_run):
                deal_rng = random.Random(stable_u64(seed, "deal", run_index, pair_index))
                deal = generate_deal(deal_rng)
                for opponent_name in opponents:
                    for candidate_name, candidate_agent in candidates.items():
                        key = (candidate_name, opponent_name, run_index, pair_index)
                        if key in completed:
                            continue
                        pair_result, hand_results = run_paired_deal(
                            game=game,
                            deal=deal,
                            candidate_agent=candidate_agent,
                            opponent_agent=opponent_agents[opponent_name],
                            candidate_name=candidate_name,
                            opponent_name=opponent_name,
                            run_index=run_index,
                            pair_index=pair_index,
                            master_seed=seed,
                            decision_logger=decision_logger,
                        )
                        pair_logger.write(pair_to_row(pair_result))
                        for hand in hand_results:
                            hand_logger.write(hand_to_row(hand))
                        done += 1
                        if done % 250 == 0 or done == total:
                            print(
                                f"[PAIR] {done}/{total} {candidate_name} vs {opponent_name} "
                                f"utility={pair_result.pair_mean_utility:+.3f}",
                                flush=True,
                            )
    finally:
        hybrid.close()

    rows = read_csv_rows(pair_path)
    candidate_summary, comparisons = summarize_final_comparison(rows, seed=seed)
    write_csv(args.output / "candidate_summary.csv", candidate_summary)
    write_csv(args.output / "hybrid_vs_blueprint.csv", comparisons)
    write_json(
        args.output / "_COMPLETE.json",
        {"status": "complete", "pair_jobs": len(rows), "primary_scope": "PRIMARY_EQUAL_WEIGHT"},
    )
    print(f"COMPLETE: {args.output}", flush=True)


if __name__ == "__main__":
    main()
