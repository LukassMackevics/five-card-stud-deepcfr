from __future__ import annotations

"""Official DeepCFR blueprint characterization against frozen baselines."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyspiel

from agents.common import stable_u64
from agents.deepcfr import DeepCFRAgent
from agents.opponents import PRIMARY_OPPONENTS, build_opponent
from evaluation import DEFAULT_GAME, EVALUATION_VERSION
from evaluation.experiment_io import (
    ensure_run_lock, prepare_output, read_csv_rows, sha256_file, source_hashes, write_json,
)
from evaluation.match_runner import (
    CsvLogger, generate_deal, hand_to_row, pair_to_row, run_paired_deal,
)
from evaluation.reporting import summarize_single_candidate, write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "deepcfr_final" / "final_policy.pt"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "evaluation.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "blueprint_characterization"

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


class _RowBuffer:
    """
    Collect decision rows inside a worker.

    Workers never write directly to shared CSV files.
    The main process handles all CSV output.
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def write(self, row: dict) -> None:
        self.rows.append(row)


_WORKER: dict = {}


def _init_pair_worker(
    model_path: str, device: str, equity_samples: int,
    opponents: tuple[str, ...], seed: int, record_decisions: bool,
) -> None:
    """
    Initialize one worker process.

    The game and DeepCFR model are loaded once per worker,
    not once per paired deal.

    Opponent equity calculations remain sequential within
    each worker, while different pairs run concurrently.
    """
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _WORKER.clear()
    _WORKER.update(
        game=pyspiel.load_game(DEFAULT_GAME),
        blueprint=DeepCFRAgent(Path(model_path), device=device),
        opponents={
            name: build_opponent(name, monte_carlo_samples=equity_samples)
            for name in opponents
        },
        seed=seed,
        record_decisions=record_decisions,
    )


def _run_pair_job(job: tuple[int, int, str]) -> tuple[dict, list[dict], list[dict]]:
    """
    Run one complete paired-deal task.

    Both player positions are evaluated using the same
    deterministic card deal.

    Returns:
        pair_row
        hand_rows
        decision_rows
    """
    run_index, pair_index, opponent_name = job
    seed = _WORKER["seed"]
    deal_rng = random.Random(stable_u64(seed, "deal", run_index, pair_index))
    deal = generate_deal(deal_rng)
    decision_buffer = _RowBuffer() if _WORKER["record_decisions"] else None

    pair_result, hand_results = run_paired_deal(
        game=_WORKER["game"],
        deal=deal,
        candidate_agent=_WORKER["blueprint"],
        opponent_agent=_WORKER["opponents"][opponent_name],
        candidate_name="DeepCFR",
        opponent_name=opponent_name,
        run_index=run_index,
        pair_index=pair_index,
        master_seed=seed,
        decision_logger=decision_buffer,
    )
    return (
        pair_to_row(pair_result),
        [hand_to_row(hand) for hand in hand_results],
        decision_buffer.rows if decision_buffer is not None else [],
    )


def _pending_jobs(runs: int, pairs_per_run: int, opponents: list[str], completed: set):
    """
    Generate jobs in a fixed deterministic order.

    Already completed pairs are skipped when resuming.
    """
    for run_index in range(runs):
        for pair_index in range(pairs_per_run):
            for opponent_name in opponents:
                key = ("DeepCFR", opponent_name, run_index, pair_index)
                if key not in completed:
                    yield run_index, pair_index, opponent_name


def _resume_repair(path: Path, fields: list[str], completed: set) -> None:
    """
    Remove incomplete hand or decision records after
    an interrupted experiment.

    pairs.csv acts as the commit log, because a pair row
    is always written after its hands and decisions.
    """
    if not path.exists():
        return
    if path.stat().st_size == 0:
        return

    rows = read_csv_rows(path)
    kept = [
        row for row in rows
        if (row["candidate"], row["opponent"], int(row["run"]), int(row["pair"]))
        in completed
    ]
    if len(kept) == len(rows):
        return

    temporary_path = path.with_name(path.name + ".repair.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    os.replace(temporary_path, path)
    print(f"[RESUME] Removed {len(rows) - len(kept)} orphan rows from {path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--pairs-per-run", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--equity-samples", type=int, default=2048,
                        help="Monte Carlo samples per opponent equity estimate")
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of parallel paired-deal workers")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-decision-log", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocol = config["blueprint_characterization"]
    runs = int(args.runs if args.runs is not None else protocol["runs"])
    pairs_per_run = int(
        args.pairs_per_run if args.pairs_per_run is not None else protocol["paired_deals_per_run"]
    )
    seed = int(args.seed if args.seed is not None else protocol["seed"])
    opponents = list(config.get("primary_opponents", PRIMARY_OPPONENTS))
    equity_samples = int(args.equity_samples)
    workers = int(args.workers)

    if not (
        runs >= 1 and pairs_per_run >= 1 and equity_samples >= 1 and workers >= 1
    ):
        parser.error("runs, pairs-per-run, equity-samples and workers must all be positive")
    if workers > 1 and args.device != "cpu":
        parser.error("Parallel evaluation requires --device cpu")
    if args.overwrite and args.resume:
        parser.error("--overwrite and --resume cannot be used together")

    if workers > 1:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"

    prepare_output(args.output, overwrite=args.overwrite, resume=args.resume)
    model_sha256 = sha256_file(args.model)
    critical_sources = [
        "agents/common.py",
        "agents/deepcfr.py",
        "agents/opponents.py",
        "evaluation/match_runner.py",
        "evaluation/run_blueprint.py",
    ]
    lock_spec = {
        "evaluation_version": EVALUATION_VERSION,
        "stage": "blueprint_characterization",
        "game": DEFAULT_GAME,
        "candidate": "DeepCFR",
        "opponents": opponents,
        "runs": runs,
        "paired_deals_per_run": pairs_per_run,
        "seed": seed,
        "model_sha256": model_sha256,
        "device": args.device,
        "opponent_equity_samples": equity_samples,
        "pair_workers": workers,
        "decision_log": not args.no_decision_log,
        "source_hashes": source_hashes(REPO_ROOT, critical_sources),
    }
    ensure_run_lock(args.output, lock_spec)

    pair_path = args.output / "pairs.csv"
    hand_path = args.output / "hands.csv"
    decision_path = args.output / "decisions.csv"
    existing = read_csv_rows(pair_path) if args.resume else []
    completed = {
        (row["candidate"], row["opponent"], int(row["run"]), int(row["pair"]))
        for row in existing
    }
    if args.resume:
        _resume_repair(hand_path, HAND_FIELDS, completed)
        if not args.no_decision_log:
            _resume_repair(decision_path, DECISION_FIELDS, completed)

    pair_logger = CsvLogger(pair_path, PAIR_FIELDS)
    hand_logger = CsvLogger(hand_path, HAND_FIELDS)
    decision_logger = None if args.no_decision_log else CsvLogger(decision_path, DECISION_FIELDS)

    write_json(
        args.output / "experiment_config.json",
        {
            "evaluation_version": EVALUATION_VERSION,
            "stage": "blueprint_characterization",
            "game": DEFAULT_GAME,
            "candidate": "DeepCFR",
            "opponents": opponents,
            "runs": runs,
            "paired_deals_per_run": pairs_per_run,
            "hands_per_opponent": runs * pairs_per_run * 2,
            "seed": seed,
            "model": str(
                args.model.relative_to(REPO_ROOT)
                if args.model.is_relative_to(REPO_ROOT) else args.model
            ),
            "model_sha256": model_sha256,
            "opponent_equity_samples": equity_samples,
            "pair_workers": workers,
            "paired_seat_swap": True,
            "common_deal_across_opponents": True,
            "decision_log": not args.no_decision_log,
        },
    )

    total = runs * pairs_per_run * len(opponents)
    done = len(completed)
    print(
        f"BLUEPRINT CHARACTERIZATION: opponents={len(opponents)} runs={runs} "
        f"pairs/run={pairs_per_run} pair_jobs={total} remaining={total - done} "
        f"workers={workers} equity_samples={equity_samples}",
        flush=True,
    )

    def save_result(result: tuple[dict, list[dict], list[dict]]) -> None:
        nonlocal done
        pair_row, hand_rows, decision_rows = result

        # A pair is committed only after its decision and hand rows are saved.
        if decision_logger is not None:
            for decision_row in decision_rows:
                decision_logger.write(decision_row)
        for hand_row in hand_rows:
            hand_logger.write(hand_row)
        pair_logger.write(pair_row)

        done += 1
        if done % 250 == 0 or done == total:
            print(
                f"[PAIR] {done}/{total} DeepCFR vs {pair_row['opponent']} "
                f"utility={float(pair_row['pair_mean_utility']):+.3f}",
                flush=True,
            )

    jobs = _pending_jobs(runs, pairs_per_run, opponents, completed)

    if workers == 1:
        _init_pair_worker(
            str(args.model), args.device, equity_samples,
            tuple(opponents), seed, not args.no_decision_log,
        )
        for job in jobs:
            save_result(_run_pair_job(job))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_pair_worker,
            initargs=(
                str(args.model), args.device, equity_samples,
                tuple(opponents), seed, not args.no_decision_log,
            ),
        ) as executor:
            # Bound in-flight jobs and commit their results in submission order.
            pending = []
            job_iterator = iter(jobs)
            for _ in range(workers * 3):
                try:
                    job = next(job_iterator)
                except StopIteration:
                    break
                pending.append(executor.submit(_run_pair_job, job))

            while pending:
                future = pending.pop(0)
                result = future.result()
                save_result(result)
                try:
                    next_job = next(job_iterator)
                    pending.append(executor.submit(_run_pair_job, next_job))
                except StopIteration:
                    pass

    rows = read_csv_rows(pair_path)
    summary = summarize_single_candidate(rows, seed=seed)
    write_csv(args.output / "summary.csv", summary)
    write_json(
        args.output / "_COMPLETE.json",
        {"status": "complete", "pair_jobs": len(rows)},
    )
    print(f"COMPLETE: {args.output}", flush=True)


if __name__ == "__main__":
    main()
