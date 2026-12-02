from __future__ import annotations

"""Small shared helpers for all poker agents.

This module contains no training or evaluation logic.  It only defines the
three game actions, observation parsing, policy normalization, sampling helpers,
and the Python equivalent of the 24-card hand evaluator.
"""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np

FOLD = 0
CALL = 1  # Check when nothing is owed, Call otherwise.
RAISE = 2

RANKS = "9TJQKA"
SUITS = "cdhs"
RANK_TO_INT = {r: i for i, r in enumerate(RANKS)}
FULL_DECK = tuple(r + s for s in SUITS for r in RANKS)


@dataclass
class PolicyOutput:
    """Action probabilities plus optional diagnostics.

    The evaluator samples the actual action.  Separating policy computation
    from action sampling lets different candidate agents share the same random
    numbers in paired experiments.
    """

    probs: Dict[int, float]
    info: Dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    name = "BaseAgent"

    def reset_hand(self) -> None:
        """Clear per-hand caches if an agent has any."""

    def action_probabilities(
        self,
        state,
        player: int,
        *,
        decision_seed: int | None = None,
    ) -> PolicyOutput:
        raise NotImplementedError

    def close(self) -> None:
        """Release worker pools/resources if an agent owns them."""


def stable_u64(*parts: object) -> int:
    raw = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & ((1 << 63) - 1)


def stable_uniform(*parts: object) -> float:
    return (float(stable_u64(*parts)) + 0.5) / float(1 << 63)


def normalize_policy(
    probs: Mapping[int, float],
    legal_actions: Sequence[int],
) -> Dict[int, float]:
    legal = [int(a) for a in legal_actions]
    if not legal:
        raise ValueError("Cannot normalize a policy with no legal actions.")
    out = {a: max(0.0, float(probs.get(a, 0.0))) for a in legal}
    total = float(sum(out.values()))
    if total <= 1e-15:
        return {a: 1.0 / len(legal) for a in legal}
    return {a: v / total for a, v in out.items()}


def choose_with_uniform(
    probs: Mapping[int, float],
    legal_actions: Sequence[int],
    u: float,
) -> int:
    """Sample a discrete policy using a caller-supplied U(0,1) number."""
    policy = normalize_policy(probs, legal_actions)
    cumulative = 0.0
    for action in sorted(policy):
        cumulative += policy[action]
        if float(u) < cumulative:
            return int(action)
    return int(sorted(policy)[-1])


def choose_with_rng(
    probs: Mapping[int, float],
    legal_actions: Sequence[int],
    rng: np.random.Generator,
) -> int:
    return choose_with_uniform(probs, legal_actions, float(rng.random()))


def parse_bracket_value(text: str, key: str, default: str = "") -> str:
    match = re.search(rf"\[{re.escape(key)}=([^\]]*)\]", text)
    return match.group(1) if match else default


def parse_cards(csv_text: str, count: int = 4) -> list[str]:
    if not csv_text:
        return ["--"] * count
    cards = [x.strip() for x in csv_text.split(",")]
    cards += ["--"] * max(0, count - len(cards))
    return cards[:count]


def parse_int_list(csv_text: str, count: int = 2) -> list[int]:
    if not csv_text:
        return [0] * count
    out: list[int] = []
    for item in csv_text.split(","):
        try:
            out.append(int(item.strip()))
        except ValueError:
            out.append(0)
    out += [0] * max(0, count - len(out))
    return out[:count]


def parse_observation(state, player: int) -> dict[str, Any]:
    """Read only information legally visible to ``player``."""
    text = state.observation_string(int(player))
    return {
        "round": int(parse_bracket_value(text, "Round", "0")),
        "current_player": int(parse_bracket_value(text, "Cur", "-1")),
        "pot": int(parse_bracket_value(text, "Pot", "0")),
        "hidden": parse_bracket_value(text, "Hidden", "--"),
        "own_up": parse_cards(parse_bracket_value(text, "OwnUp", "")),
        "opp_up": parse_cards(parse_bracket_value(text, "OppUp", "")),
        "total_contrib": parse_int_list(parse_bracket_value(text, "Contrib", "0,0")),
        "round_contrib": parse_int_list(parse_bracket_value(text, "RoundContrib", "0,0")),
        "raises": int(parse_bracket_value(text, "Raises", "0")),
        "raw": text,
    }


def visible_own_cards(obs: Mapping[str, Any]) -> list[str]:
    return [c for c in [obs["hidden"], *obs["own_up"]] if c not in ("--", "??", "")]


def visible_opponent_cards(obs: Mapping[str, Any]) -> list[str]:
    return [c for c in obs["opp_up"] if c not in ("--", "??", "")]


def betting_amounts(
    state,
    player: int,
    first_bet: int = 2,
    second_bet: int = 4,
) -> dict[str, int]:
    obs = parse_observation(state, player)
    contributions = obs["round_contrib"]
    current_bet = max(contributions)
    to_call = max(0, current_bet - contributions[int(player)])
    bet_size = first_bet if obs["round"] < 2 else second_bet
    return {
        "to_call": int(to_call),
        "raise_increment": int(bet_size),
        "raise_cost": int(to_call + bet_size),
        "raise_to": int(contributions[int(player)] + to_call + bet_size),
    }


def action_name(action: int, to_call: int = 0) -> str:
    if int(action) == FOLD:
        return "FOLD"
    if int(action) == CALL:
        return "CHECK" if int(to_call) == 0 else "CALL"
    if int(action) == RAISE:
        return "RAISE"
    return f"ACTION_{action}"


def evaluate_five_cards(cards: Iterable[str]) -> tuple[int, ...]:
    """Python equivalent of the custom C++ 24-card hand evaluator."""
    cards = list(cards)
    if len(cards) != 5:
        raise ValueError("Exactly five cards are required.")

    ranks = [RANK_TO_INT[c[0]] for c in cards]
    suits = [c[1] for c in cards]
    counts = Counter(ranks)
    groups = sorted(
        ((n, r) for r, n in counts.items()),
        key=lambda x: (x[0], x[1]),
        reverse=True,
    )

    unique = sorted(set(ranks))
    straight = len(unique) == 5 and unique[-1] - unique[0] == 4
    straight_high = unique[-1] if straight else -1
    flush = len(set(suits)) == 1
    desc = sorted(ranks, reverse=True)

    if straight and flush:
        return (8, straight_high)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *desc)
    if straight:
        return (4, straight_high)
    if groups[0][0] == 3:
        kickers = sorted((r for r in ranks if r != groups[0][1]), reverse=True)
        return (3, groups[0][1], *kickers)
    if groups[0][0] == 2 and groups[1][0] == 2:
        high_pair = max(groups[0][1], groups[1][1])
        low_pair = min(groups[0][1], groups[1][1])
        kicker = next(r for r in ranks if r not in (high_pair, low_pair))
        return (2, high_pair, low_pair, kicker)
    if groups[0][0] == 2:
        pair = groups[0][1]
        kickers = sorted((r for r in ranks if r != pair), reverse=True)
        return (1, pair, *kickers)
    return (0, *desc)
