from __future__ import annotations

"""Paired-deal match execution.

The evaluator never reimplements poker rules.  It only supplies chance cards
and agent actions to the custom OpenSpiel FiveCardStudState.
"""

from dataclasses import dataclass
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

from agents.common import BaseAgent, choose_with_uniform, parse_observation, stable_u64, stable_uniform

DECK_SIZE = 24
CARDS_PER_HAND = 10


@dataclass(frozen=True)
class Deal:
    chance_actions: tuple[int, ...]

    def sha256(self) -> str:
        raw = ",".join(str(x) for x in self.chance_actions).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class HandResult:
    candidate: str
    opponent: str
    run: int
    pair: int
    hand_variant: int
    candidate_seat: int
    return_candidate: float
    return_opponent: float
    terminal_reason: str
    deal_sha256: str
    actions: int


@dataclass
class PairResult:
    candidate: str
    opponent: str
    run: int
    pair: int
    pair_mean_utility: float
    hand0_utility: float
    hand1_utility: float
    deal_sha256: str


class CsvLogger:
    def __init__(self, path: Path, fieldnames: list[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._initialized = self.path.exists() and self.path.stat().st_size > 0

    def write(self, row: dict) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
            if not self._initialized:
                writer.writeheader()
                self._initialized = True
            writer.writerow({key: row.get(key, "") for key in self.fieldnames})
            handle.flush()


def generate_deal(rng: random.Random) -> Deal:
    return Deal(tuple(int(x) for x in rng.sample(range(DECK_SIZE), CARDS_PER_HAND)))


def swap_deal_seats(deal: Deal) -> Deal:
    cards = list(deal.chance_actions)
    if len(cards) != CARDS_PER_HAND:
        raise ValueError(f"Expected {CARDS_PER_HAND} chance actions, got {len(cards)}")
    swapped: list[int] = []
    for i in range(0, CARDS_PER_HAND, 2):
        swapped.extend([cards[i + 1], cards[i]])
    return Deal(tuple(swapped))


def _seat_cards(deal: Deal, seat: int) -> tuple[int, ...]:
    return tuple(deal.chance_actions[int(seat)::2])


def validate_paired_deal(original: Deal, swapped: Deal) -> None:
    if len(set(original.chance_actions)) != CARDS_PER_HAND:
        raise AssertionError("Original deal contains duplicate cards.")
    if len(set(swapped.chance_actions)) != CARDS_PER_HAND:
        raise AssertionError("Swapped deal contains duplicate cards.")
    if _seat_cards(original, 0) != _seat_cards(swapped, 1):
        raise AssertionError("P0 cards were not preserved when moving to P1.")
    if _seat_cards(original, 1) != _seat_cards(swapped, 0):
        raise AssertionError("P1 cards were not preserved when moving to P0.")


def _terminal_reason(state) -> str:
    text = state.to_string()
    return "fold" if re.search(r"folded=(true|1)", text, flags=re.I) else "showdown"


def _decision_row(
    *,
    candidate: str,
    opponent: str,
    run_index: int,
    pair_index: int,
    hand_variant: int,
    player: int,
    role: str,
    agent_name: str,
    decision_index: int,
    state,
    output,
    action: int,
    decision_seed: int,
    action_uniform: float,
) -> dict:
    obs = parse_observation(state, int(player))
    legal = [int(a) for a in state.legal_actions()]
    return {
        "candidate": candidate,
        "opponent": opponent,
        "run": int(run_index),
        "pair": int(pair_index),
        "hand_variant": int(hand_variant),
        "player": int(player),
        "role": role,
        "agent": agent_name,
        "decision_index": int(decision_index),
        "round": int(obs["round"]),
        "pot": int(obs["pot"]),
        "legal_actions": json.dumps(legal, separators=(",", ":")),
        "history": json.dumps([int(a) for a in state.history()], separators=(",", ":")),
        "observation": obs["raw"],
        "action": int(action),
        "policy": json.dumps({str(k): float(v) for k, v in output.probs.items()}, separators=(",", ":")),
        "decision_seed": int(decision_seed),
        "action_uniform": float(action_uniform),
        "phase": str(output.info.get("phase", output.info.get("source", ""))),
        "latency_ms": output.info.get("latency_ms", ""),
        "estimated_equity": output.info.get("estimated_equity", ""),
        "info_json": json.dumps(output.info, separators=(",", ":"), ensure_ascii=False),
    }


def play_hand(
    *,
    game,
    deal: Deal,
    candidate_agent: BaseAgent,
    opponent_agent: BaseAgent,
    candidate_name: str,
    opponent_name: str,
    candidate_seat: int,
    run_index: int,
    pair_index: int,
    hand_variant: int,
    master_seed: int,
    decision_logger: CsvLogger | None = None,
) -> HandResult:
    state = game.new_initial_state()
    candidate_agent.reset_hand()
    opponent_agent.reset_hand()

    deal_index = 0
    role_decisions = {"candidate": 0, "opponent": 0}
    action_count = 0

    while not state.is_terminal():
        if state.is_chance_node():
            if deal_index >= len(deal.chance_actions):
                raise RuntimeError("Deal exhausted before terminal state.")
            action = int(deal.chance_actions[deal_index])
            legal = [int(a) for a, _ in state.chance_outcomes()]
            if action not in legal:
                raise RuntimeError(
                    f"Forced deal card {action} is illegal at chance index {deal_index}."
                )
            state.apply_action(action)
            deal_index += 1
            continue

        player = int(state.current_player())
        if player == int(candidate_seat):
            role = "candidate"
            agent = candidate_agent
        else:
            role = "opponent"
            agent = opponent_agent

        decision_index = role_decisions[role]
        role_decisions[role] += 1
        decision_seed = stable_u64(
            master_seed,
            "policy",
            run_index,
            pair_index,
            hand_variant,
            role,
            decision_index,
        )
        action_uniform = stable_uniform(
            master_seed,
            "action",
            run_index,
            pair_index,
            hand_variant,
            role,
            decision_index,
        )

        output = agent.action_probabilities(
            state,
            player,
            decision_seed=int(decision_seed),
        )
        legal = [int(a) for a in state.legal_actions()]
        action = choose_with_uniform(output.probs, legal, action_uniform)

        if decision_logger is not None:
            decision_logger.write(
                _decision_row(
                    candidate=candidate_name,
                    opponent=opponent_name,
                    run_index=run_index,
                    pair_index=pair_index,
                    hand_variant=hand_variant,
                    player=player,
                    role=role,
                    agent_name=agent.name,
                    decision_index=decision_index,
                    state=state,
                    output=output,
                    action=action,
                    decision_seed=decision_seed,
                    action_uniform=action_uniform,
                )
            )

        state.apply_action(int(action))
        action_count += 1

    returns = [float(x) for x in state.returns()]
    candidate_return = returns[int(candidate_seat)]
    opponent_return = returns[1 - int(candidate_seat)]
    if abs(candidate_return + opponent_return) > 1e-9:
        raise AssertionError("Five-Card Stud terminal returns are not zero-sum.")

    return HandResult(
        candidate=candidate_name,
        opponent=opponent_name,
        run=int(run_index),
        pair=int(pair_index),
        hand_variant=int(hand_variant),
        candidate_seat=int(candidate_seat),
        return_candidate=float(candidate_return),
        return_opponent=float(opponent_return),
        terminal_reason=_terminal_reason(state),
        deal_sha256=deal.sha256(),
        actions=int(action_count),
    )


def run_paired_deal(
    *,
    game,
    deal: Deal,
    candidate_agent: BaseAgent,
    opponent_agent: BaseAgent,
    candidate_name: str,
    opponent_name: str,
    run_index: int,
    pair_index: int,
    master_seed: int,
    decision_logger: CsvLogger | None = None,
) -> tuple[PairResult, list[HandResult]]:
    swapped = swap_deal_seats(deal)
    validate_paired_deal(deal, swapped)

    first = play_hand(
        game=game,
        deal=deal,
        candidate_agent=candidate_agent,
        opponent_agent=opponent_agent,
        candidate_name=candidate_name,
        opponent_name=opponent_name,
        candidate_seat=0,
        run_index=run_index,
        pair_index=pair_index,
        hand_variant=0,
        master_seed=master_seed,
        decision_logger=decision_logger,
    )
    second = play_hand(
        game=game,
        deal=swapped,
        candidate_agent=candidate_agent,
        opponent_agent=opponent_agent,
        candidate_name=candidate_name,
        opponent_name=opponent_name,
        candidate_seat=1,
        run_index=run_index,
        pair_index=pair_index,
        hand_variant=1,
        master_seed=master_seed,
        decision_logger=decision_logger,
    )

    pair = PairResult(
        candidate=candidate_name,
        opponent=opponent_name,
        run=int(run_index),
        pair=int(pair_index),
        pair_mean_utility=float((first.return_candidate + second.return_candidate) / 2.0),
        hand0_utility=float(first.return_candidate),
        hand1_utility=float(second.return_candidate),
        deal_sha256=deal.sha256(),
    )
    return pair, [first, second]


def hand_to_row(result: HandResult) -> dict:
    return result.__dict__.copy()


def pair_to_row(result: PairResult) -> dict:
    return result.__dict__.copy()
