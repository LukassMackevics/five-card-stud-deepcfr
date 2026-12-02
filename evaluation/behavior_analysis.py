from __future__ import annotations

"""Reproducible descriptive analysis of logged DeepCFR decisions.

Basic action statistics are calculated for all logged candidate decisions.
Optional showdown equity is calculated either for a uniform sample of decision
rows or for ALL candidate decisions. Equity uses per-decision seeds recorded
in decisions.csv. Parallel workers use independent OpenSpiel game instances.

Examples (from the project root):
    python -m evaluation.behavior_analysis results/blueprint_final/decisions.csv
    PYTHONPATH="$PWD/open_spiel:$PWD" python -m evaluation.behavior_analysis \
        results/blueprint_final/decisions.csv --equity-all --samples 4096 --workers 16

Results are written only after the relevant calculations complete; there are
no intermediate equity checkpoints. An interrupted full-equity run must restart.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

ACTION_NAMES = ("fold", "check", "call", "raise")
EQUITY_LABELS = ("00-20%", "20-40%", "40-60%", "60-80%", "80-100%")
REQUIRED_COLUMNS = {
    "candidate", "opponent", "run", "pair", "hand_variant",
    "player", "role", "round", "action", "legal_actions",
    "policy", "observation", "history", "decision_seed",
}
ROUND_CONTRIB_PATTERN = re.compile(r"\[RoundContrib=([^\]]+)\]")


def describe_action(action: int, to_call: int) -> str:
    if action == 0:
        return "fold"
    if action == 1:
        return "call" if to_call > 0 else "check"
    if action == 2:
        return "raise"
    raise ValueError(f"Unknown player action ID: {action}")


def get_to_call(observation: str, player: int) -> int:
    """Compute legal call cost from the logged pre-decision observation.

    In this project's Fixed-Limit Five-Card Stud, current_bet is the maximum
    of the two RoundContrib values, and CALL is also used for CHECK.
    """
    match = ROUND_CONTRIB_PATTERN.search(observation)
    if match is None:
        raise ValueError("Missing [RoundContrib=...] in logged observation")
    try:
        contributions = [int(x.strip()) for x in match.group(1).split(",")]
    except ValueError as exc:
        raise ValueError(f"Invalid RoundContrib: {match.group(1)!r}") from exc
    if len(contributions) != 2 or player not in (0, 1):
        raise ValueError(f"Invalid player/contributions: {player}, {contributions}")
    return max(0, max(contributions) - contributions[player])


def parse_decision(row: dict[str, str]) -> tuple[int, set[int], dict[int, float], int, int]:
    r = int(row["round"])
    if not 0 <= r <= 3:
        raise ValueError(f"Round must be 0..3, got {r}")
    player = int(row["player"])
    action = int(row["action"])
    legal = {int(x) for x in json.loads(row["legal_actions"])}
    policy = {int(k): float(v) for k, v in json.loads(row["policy"]).items()}
    if not legal or not legal.issubset({0, 1, 2}) or action not in legal:
        raise ValueError(f"Chosen action {action} or legal actions invalid: {legal}")
    to_call = get_to_call(row["observation"], player)
    if to_call == 0 and 0 in legal:
        raise ValueError("FOLD legal when CHECK is possible: inconsistent log")
    for a in legal:
        p = policy.get(a, 0.0)
        if not math.isfinite(p) or p < -1e-8 or p > 1.00000001:
            raise ValueError(f"Invalid policy probability for action {a}: {p}")
    total = sum(policy.get(a, 0.0) for a in legal)
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"Policy probabilities over legal actions sum to {total}, expected 1")
    return r, legal, policy, to_call, player


@dataclass
class ActionStats:
    decisions: int = 0
    chosen: Counter[str] = field(default_factory=Counter)
    legal: Counter[str] = field(default_factory=Counter)
    probability_sum: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def add(self, action: int, legal: set[int], policy: dict[int, float], to_call: int) -> None:
        self.decisions += 1
        self.chosen[describe_action(action, to_call)] += 1
        for a in legal:
            name = describe_action(a, to_call)
            self.legal[name] += 1
            self.probability_sum[name] += policy.get(a, 0.0)

    def columns(self) -> dict[str, int | float | None]:
        result: dict[str, int | float | None] = {"decisions": self.decisions}
        for name in ACTION_NAMES:
            chosen = self.chosen[name]
            opportunities = self.legal[name]
            result[f"{name}_n"] = chosen
            result[f"{name}_percent_all"] = round(100 * chosen / self.decisions, 4) if self.decisions else None
            result[f"{name}_legal_n"] = opportunities
            result[f"{name}_percent_when_legal"] = (
                round(100 * chosen / opportunities, 4) if opportunities else None
            )
            result[f"{name}_mean_policy_when_legal"] = (
                round(self.probability_sum[name] / opportunities, 6)
                if opportunities else None
            )
        return result


def equity_bin(equity: float) -> str:
    if not 0.0 <= equity <= 1.0:
        raise ValueError(f"Equity outside [0,1]: {equity}")
    return EQUITY_LABELS[min(4, int(equity * 5))]


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def order_group_keys(keys: Iterable[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return sorted(keys, key=lambda k: tuple(str(v) for v in k))


def aggregate_group_rows(groups: dict[tuple[str, ...], ActionStats], fields: list[str]) -> list[dict[str, Any]]:
    return [dict(zip(fields, key), **groups[key].columns()) for key in order_group_keys(groups)]


def collect_logged_decisions(args: argparse.Namespace) -> tuple[dict[str, dict], list[dict[str, str]], int, int]:
    """One streaming pass, keeping only optional sampled rows in RAM."""
    overall = ActionStats()
    by_round: dict[tuple[str, ...], ActionStats] = defaultdict(ActionStats)
    by_opponent: dict[tuple[str, ...], ActionStats] = defaultdict(ActionStats)
    by_opp_round: dict[tuple[str, ...], ActionStats] = defaultdict(ActionStats)
    by_seat_round: dict[tuple[str, ...], ActionStats] = defaultdict(ActionStats)

    reservoir: list[dict[str, str]] = []
    rng = random.Random(args.sample_seed)
    scanned = 0
    matches = 0

    with args.decisions.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("Input decisions.csv has no header")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Input decisions.csv missing columns: {sorted(missing)}")

        for row in reader:
            scanned += 1
            if row.get("candidate") != args.candidate or row.get("role") != "candidate":
                continue
            matches += 1
            try:
                r, legal, policy, to_call, seat = parse_decision(row)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Malformed matching decision at CSV line {scanned + 1}: {exc}") from exc

            action = int(row["action"])
            opponent = row["opponent"]
            r_label = str(r + 1)
            seat_label = f"P{seat}"
            for acc in (
                overall,
                by_round[(r_label,)],
                by_opponent[(opponent,)],
                by_opp_round[(opponent, r_label)],
                by_seat_round[(seat_label, r_label)],
            ):
                acc.add(action, legal, policy, to_call)

            if args.equity_sample > 0:
                size = args.equity_sample
                if len(reservoir) < size:
                    reservoir.append(dict(row))
                else:
                    j = rng.randrange(matches)
                    if j < size:
                        reservoir[j] = dict(row)

    if matches == 0:
        raise ValueError(f"No decisions with candidate={args.candidate!r}, role='candidate'")
    return {
        "overall": {"stats": overall},
        "round": by_round,
        "opponent": by_opponent,
        "opponent_round": by_opp_round,
        "seat_round": by_seat_round,
    }, reservoir, scanned, matches


# Initialized inside each worker. C++ pyspiel.Game objects are never pickled.
_WORKER_GAME: Any = None
_WORKER_REPLAY: Any = None
_WORKER_ESTIMATE: Any = None
_WORKER_SAMPLES: int = 4096


def _init_equity_worker(game_spec: str, samples: int) -> None:
    global _WORKER_GAME, _WORKER_REPLAY, _WORKER_ESTIMATE, _WORKER_SAMPLES
    import pyspiel
    from agents.online_refinement import replay_history
    from agents.opponents import estimate_visible_equity

    _WORKER_GAME = pyspiel.load_game(game_spec)
    _WORKER_REPLAY = replay_history
    _WORKER_ESTIMATE = estimate_visible_equity
    _WORKER_SAMPLES = samples


def _equity_chunk(chunk: list[tuple[int, dict[str, str]]]) -> list[dict[str, Any]]:
    """Compute equity and preserve the original order of decisions in the chunk."""
    output: list[dict[str, Any]] = []
    for index, row in chunk:
        try:
            r, legal, policy, to_call, seat = parse_decision(row)
            state = _WORKER_REPLAY(_WORKER_GAME, json.loads(row["history"]))
            if state.is_terminal() or state.is_chance_node() or int(state.current_player()) != seat:
                raise ValueError("Replayed state has wrong acting player or node type")
            if {int(a) for a in state.legal_actions()} != legal:
                raise ValueError("Replayed legal actions differ from the log")
            if state.observation_string(seat) != row["observation"]:
                raise ValueError("Replayed observation differs from the log")
            if len(state.information_state_tensor(seat)) != 291:
                raise ValueError(
                    "Wrong pyspiel build: expected 291-dimensional information state. "
                    "Use the project's open_spiel/ directory in PYTHONPATH."
                )
            equity = float(_WORKER_ESTIMATE(
                state, seat, samples=_WORKER_SAMPLES, seed=int(row["decision_seed"]),
            ))
            if not math.isfinite(equity):
                raise ValueError("Equity estimator returned a non-finite value")
            label = equity_bin(equity)
            output.append({
                "row_index": index,
                "opponent": row["opponent"],
                "run": row["run"],
                "pair": row["pair"],
                "hand_variant": row["hand_variant"],
                "seat": f"P{seat}",
                "round": r + 1,
                "equity": round(equity, 6),
                "equity_bin": label,
                "to_call": to_call,
                "raise_legal": int(2 in legal),
                "action": describe_action(int(row["action"]), to_call),
                "policy_raise_if_legal": round(policy.get(2, 0.0), 6) if 2 in legal else None,
                "legal_actions": json.dumps(sorted(legal), separators=(",", ":")),
                "policy": json.dumps(policy, sort_keys=True, separators=(",", ":")),
            })
        except Exception as exc:
            raise RuntimeError(
                f"Equity failed at selected decision #{index}; "
                f"opponent={row.get('opponent')}, run={row.get('run')}, "
                f"pair={row.get('pair')}: {exc}"
            ) from exc
    return output


def _iter_candidate_rows(path: Path, candidate: str) -> Iterator[dict[str, str]]:
    """Stream all candidate rows without storing 208k input dictionaries in RAM."""
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("candidate") == candidate and row.get("role") == "candidate":
                yield row


def _iter_chunks(
    rows: Iterable[dict[str, str]], chunk_size: int
) -> Iterator[list[tuple[int, dict[str, str]]]]:
    chunk: list[tuple[int, dict[str, str]]] = []
    for index, row in enumerate(rows, 1):
        chunk.append((index, row))
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _aggregate_equity_record(
    groups: dict[tuple[str, str], ActionStats], record: dict[str, Any]
) -> None:
    action_name = record["action"]
    action_id = {"fold": 0, "check": 1, "call": 1, "raise": 2}[action_name]
    legal = set(json.loads(record["legal_actions"]))
    policy = {int(k): float(v) for k, v in json.loads(record["policy"]).items()}
    groups[(str(record["round"]), record["equity_bin"])].add(
        action_id, legal, policy, int(record["to_call"])
    )


def analyze_equity(
    args: argparse.Namespace,
    reservoir: list[dict[str, str]],
    output: Path,
    total_decisions: int,
) -> dict[str, Any]:
    """Run equity in serial or with process workers. No checkpoints are written."""
    from evaluation import DEFAULT_GAME

    source_config = args.decisions.parent / "experiment_config.json"
    if source_config.is_file():
        config = json.loads(source_config.read_text(encoding="utf-8"))
        game_spec = config.get("game", DEFAULT_GAME)
    else:
        game_spec = DEFAULT_GAME

    count = total_decisions if args.equity_all else len(reservoir)
    rows: Iterable[dict[str, str]] = (
        _iter_candidate_rows(args.decisions, args.candidate)
        if args.equity_all else reservoir
    )
    chunks = _iter_chunks(rows, args.chunk_size)
    grouped: dict[tuple[str, str], ActionStats] = defaultdict(ActionStats)
    records: list[dict[str, Any]] = []
    completed = 0
    next_report = 1000

    print(
        f"Starting equity: {count:,} decisions, "
        f"{args.samples} MC samples, {args.workers} worker(s)",
        flush=True,
    )

    def handle_chunk(batch: list[dict[str, Any]]) -> None:
        nonlocal completed, next_report
        for record in batch:
            if int(record["row_index"]) != completed + 1:
                raise ValueError("Worker results are missing, duplicated or out of order")
            _aggregate_equity_record(grouped, record)
            records.append(record)
            completed += 1
        if completed >= next_report or completed == count:
            print(f"Equity: {completed:,}/{count:,} decisions", flush=True)
            next_report = ((completed // 1000) + 1) * 1000

    if args.workers == 1:
        _init_equity_worker(game_spec, args.samples)
        for chunk in chunks:
            handle_chunk(_equity_chunk(chunk))
    else:
        # spawn safely initializes OpenSpiel within every process; imap keeps
        # ordered output while limiting queued tasks/memory.
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=args.workers,
            initializer=_init_equity_worker,
            initargs=(game_spec, args.samples),
        ) as pool:
            for batch in pool.imap(_equity_chunk, chunks, chunksize=1):
                handle_chunk(batch)

    if completed != count:
        raise ValueError(f"Expected {count} equity results; got {completed}")

    # Final outputs only, after every equity result has been computed.
    by_equity = sorted(grouped, key=lambda k: (int(k[0]), EQUITY_LABELS.index(k[1])))
    write_table(output / "equity_bin_policy.csv", [
        {"round": r, "equity_bin": label, **grouped[(r, label)].columns()}
        for r, label in by_equity
    ])
    write_table(output / "equity_sampled_decisions.csv", records)
    return {
        "sample_method": (
            "all candidate decision rows" if args.equity_all
            else "uniform reservoir sample of candidate decision rows"
        ),
        "sample_size": count,
        "sample_seed": None if args.equity_all else args.sample_seed,
        "monte_carlo_samples_early_rounds": args.samples,
        "last_round_method": "exact enumeration over possible opponent hidden cards",
        "game": game_spec,
        "workers": args.workers,
        "chunk_size": args.chunk_size,
        "checkpointing": False,
        "note": (
            "Showdown equity ignores opponent-action-conditioned hidden-card ranges. "
            "These are descriptive decision statistics, not action value, bluff "
            "classification, best response or exploitability. "
            "Decisions from the same hand are correlated."
        ),
    }


def maybe_plot_action_rates(output: Path, rows: list[dict[str, Any]]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    # Plot chosen actions per round, as a percentage of all decision opportunities.
    rounds = [int(row["round"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bottom = [0.0] * len(rows)
    for name in ACTION_NAMES:
        values = [float(row[f"{name}_percent_all"] or 0.0) for row in rows]
        ax.bar(rounds, values, bottom=bottom, label=name.capitalize())
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_xlabel("Betting round")
    ax.set_ylabel("Chosen actions (% of decisions)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "actions_by_round.png", dpi=180)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descriptive DeepCFR action/equity analysis"
    )
    parser.add_argument("decisions", type=Path, help="Logged decisions.csv")
    parser.add_argument("--candidate", default="DeepCFR")
    parser.add_argument("--output", type=Path, default=None)
    equity_mode = parser.add_mutually_exclusive_group()
    equity_mode.add_argument(
        "--equity-sample", type=int, default=0,
        help="N = uniformly sample N decisions for equity; default 0 = skip equity",
    )
    equity_mode.add_argument(
        "--equity-all", action="store_true", help="Compute equity for EVERY DeepCFR decision",
    )
    parser.add_argument(
        "--samples", type=int, default=4096,
        help="Monte Carlo samples per equity estimate in rounds 1–3",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=424242,
        help="Seed for selecting a random decision sample (not used with --equity-all)",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel equity worker processes (default: 1)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=64,
        help="Number of decisions assigned in a single worker task (default: 64)",
    )
    args = parser.parse_args()
    if not args.decisions.is_file():
        parser.error(f"Input file does not exist: {args.decisions}")
    if args.equity_sample < 0 or args.samples < 1 or args.workers < 1 or args.chunk_size < 1:
        parser.error("equity-sample must be >= 0, samples/workers/chunk-size must be > 0")

    output = args.output or args.decisions.parent / "behavior_analysis_actions"
    output.mkdir(parents=True, exist_ok=True)

    groups, reservoir, scanned, matches = collect_logged_decisions(args)
    overall_row = groups["overall"]["stats"].columns()
    round_rows = aggregate_group_rows(groups["round"], ["round"])
    opponent_rows = aggregate_group_rows(groups["opponent"], ["opponent"])
    opponent_round_rows = aggregate_group_rows(groups["opponent_round"], ["opponent", "round"])
    seat_round_rows = aggregate_group_rows(groups["seat_round"], ["seat", "round"])

    metadata: dict[str, Any] = {
        "source": str(args.decisions),
        "candidate": args.candidate,
        "experiment_config": (
            json.loads((args.decisions.parent / "experiment_config.json").read_text(encoding="utf-8"))
            if (args.decisions.parent / "experiment_config.json").is_file() else None
        ),
        "csv_rows_scanned": scanned,
        "candidate_decisions_analyzed": matches,
        "round_labeling": "1-4 in outputs (0-3 in source decisions.csv)",
        "action_labeling": "Source action 0=Fold, 1=Check/Call, 2=Raise",
        "metric_notes": {
            "*_percent_all": "Chosen action / all candidate decisions in group * 100",
            "*_percent_when_legal": "Chosen action / decisions where action was legal * 100",
            "*_mean_policy_when_legal": "Average logged policy probability where action was legal",
        },
        "overall": overall_row,
        "equity_analysis_enabled": bool(args.equity_all or args.equity_sample),
        "limitations": (
            "Descriptive action rates are not action-value estimates, "
            "exploitability metrics or evidence of bluffs. Decisions from the "
            "same hand are not independent; no confidence intervals on decision rates."
        ),
    }
    if args.equity_all or args.equity_sample > 0:
        metadata["equity"] = analyze_equity(args, reservoir, output, matches)

    # Save final basic reports and graph only once all selected calculations have finished.
    write_table(output / "overall_actions.csv", [overall_row])
    write_table(output / "actions_by_round.csv", round_rows)
    write_table(output / "actions_by_opponent.csv", opponent_rows)
    write_table(output / "actions_by_opponent_round.csv", opponent_round_rows)
    write_table(output / "actions_by_seat_round.csv", seat_round_rows)
    metadata["plot_created"] = maybe_plot_action_rates(output, round_rows)
    save_json(output / "summary.json", metadata)
    print(f"Analyzed {matches:,} candidate decisions ({scanned:,} CSV rows scanned).")
    print(f"Output: {output.resolve()}")
    print("Raise (chosen / legal):", f"{overall_row['raise_percent_when_legal']:.2f}%")


if __name__ == "__main__":
    main()
