from __future__ import annotations

"""Frozen non-learning baseline opponents for thesis evaluation.

These agents are intentionally transparent.  They use only information legally
visible to the acting player and never inspect the opponent's hidden card.
They are operational stress-test baselines, not claims about optimal human
poker strategy.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from agents.common import (
    BaseAgent,
    PolicyOutput,
    CALL,
    FOLD,
    RAISE,
    FULL_DECK,
    betting_amounts,
    evaluate_five_cards,
    normalize_policy,
    parse_observation,
    visible_own_cards,
    visible_opponent_cards,
)

class RandomAgent(BaseAgent):
    name = "Random"

    def action_probabilities(self, state, player: int, *, decision_seed: int | None = None) -> PolicyOutput:
        del player, decision_seed
        legal = [int(a) for a in state.legal_actions()]
        return PolicyOutput({a: 1.0 / len(legal) for a in legal})


def _final_equity(own: list[str], opponent: list[str]) -> float:
    own_rank = evaluate_five_cards(own)
    opp_rank = evaluate_five_cards(opponent)
    return 1.0 if own_rank > opp_rank else 0.0 if own_rank < opp_rank else 0.5


def estimate_visible_equity(
    state,
    player: int,
    *,
    samples: int = 4096,
    seed: int | None = None,
) -> float:
    """Estimate showdown equity using only the acting player's legal information.

    On the final street every possible opponent hidden card is enumerated
    exactly.  Earlier streets sample all unknown future cards and the opponent's
    hidden card from the remaining 24-card deck.
    """

    obs = parse_observation(state, int(player))
    own = visible_own_cards(obs)
    opp_up = visible_opponent_cards(obs)
    known = set(own) | set(opp_up)
    remaining = [card for card in FULL_DECK if card not in known]

    own_missing = 5 - len(own)
    opp_future_missing = 4 - len(opp_up)
    unknown_needed = 1 + own_missing + opp_future_missing  # opponent hidden + future cards

    if unknown_needed == 1:
        values = [_final_equity(own, [hidden] + opp_up) for hidden in remaining]
        return float(np.mean(values)) if values else 0.5

    rng = np.random.default_rng(seed)
    total = 0.0
    count = max(1, int(samples))
    for _ in range(count):
        draw = rng.choice(remaining, size=unknown_needed, replace=False).tolist()
        index = 0
        opponent_hidden = draw[index]
        index += 1
        own_future = draw[index:index + own_missing]
        index += own_missing
        opp_future = draw[index:index + opp_future_missing]
        total += _final_equity(
            own + own_future,
            [opponent_hidden] + opp_up + opp_future,
        )
    return float(total / count)


# Legacy 2026-11-09 SimpleRuleBased rank ordering (24-card Stud deck).
_SIMPLE_RULE_RANK_TO_INT = {r: i for i, r in enumerate("9TJQKA")}


def _legacy_simple_rank_profile(cards: Sequence[str]) -> dict:
    ranks = [
        _SIMPLE_RULE_RANK_TO_INT[c[0]]
        for c in cards
        if c not in ("--", "??", "")
    ]
    counts = Counter(ranks)
    pair_ranks = sorted(
        [r for r, n in counts.items() if n == 2],
        reverse=True,
    )
    max_count = max(counts.values(), default=0)

    if max_count >= 4:
        duplicate_class = 4
    elif max_count == 3:
        duplicate_class = 3
    elif len(pair_ranks) >= 2:
        duplicate_class = 2
    elif len(pair_ranks) == 1:
        duplicate_class = 1
    else:
        duplicate_class = 0

    unique = sorted(set(ranks))
    longest_run = 0
    for start in range(len(unique)):
        run = 1
        while (
            start + run < len(unique)
            and unique[start + run] == unique[start] + run
        ):
            run += 1
        longest_run = max(longest_run, run)

    suits = Counter(
        c[1] for c in cards
        if c not in ("--", "??", "")
    )
    max_suit = max(suits.values(), default=0)

    return {
        "duplicate_class": duplicate_class,
        "highest_rank": max(ranks, default=-1),
        "pair_rank": pair_ranks[0] if pair_ranks else -1,
        "longest_run": longest_run,
        "max_suit": max_suit,
        "card_count": len(ranks),
    }

class SimpleRuleBasedAgent(BaseAgent):
    """Original deterministic rule-based opponent (2026-11-09).

    Exact action-selection logic ported from the old poker_style_agents.py.
    It evaluates only known cards, opponent exposed cards and the round.
    No Monte Carlo, equity estimation, search or hidden-card inference.
    """

    name = "SimpleRuleBased"

    def action_probabilities(self, state, player: int, *, decision_seed: int | None = None) -> PolicyOutput:
        del decision_seed  # The old strategy was entirely deterministic.
        legal = [int(a) for a in state.legal_actions()]
        if CALL not in legal:
            raise RuntimeError(f"Check/Call unexpectedly illegal: {legal}")

        obs = parse_observation(state, player)
        amounts = betting_amounts(state, player)

        own = _legacy_simple_rank_profile(visible_own_cards(obs))
        opp = _legacy_simple_rank_profile(visible_opponent_cards(obs))

        round_idx = int(obs["round"])
        to_call = int(amounts["to_call"])

        own_cat = own["duplicate_class"]
        opp_cat = opp["duplicate_class"]
        own_pair = own["pair_rank"]
        own_high = own["highest_rank"]

        very_strong = own_cat >= 2
        strong_pair = own_cat == 1 and own_pair >= _SIMPLE_RULE_RANK_TO_INT["Q"]
        any_pair = own_cat == 1
        ace_high = own_cat == 0 and own_high == _SIMPLE_RULE_RANK_TO_INT["A"]
        king_high = own_cat == 0 and own_high == _SIMPLE_RULE_RANK_TO_INT["K"]

        opponent_shows_pair = opp_cat >= 1
        opponent_shows_trips = opp_cat >= 3

        if to_call == 0:
            if RAISE in legal and very_strong:
                action = RAISE
            elif RAISE in legal and strong_pair and not opponent_shows_pair:
                action = RAISE
            else:
                action = CALL

        else:
            if very_strong:
                action = RAISE if RAISE in legal else CALL
            elif any_pair and opponent_shows_trips:
                action = FOLD if FOLD in legal else CALL
            elif any_pair:
                if strong_pair and not opponent_shows_pair and RAISE in legal:
                    action = RAISE
                else:
                    action = CALL
            elif opponent_shows_pair:
                action = FOLD if FOLD in legal else CALL
            elif round_idx <= 1 and (ace_high or king_high):
                action = CALL
            elif round_idx == 2 and ace_high:
                action = CALL
            elif round_idx == 3 and ace_high and not opponent_shows_pair:
                action = CALL
            else:
                action = FOLD if FOLD in legal else CALL

        return PolicyOutput(
            {a: 1.0 if a == action else 0.0 for a in legal},
            {
                "style_name": "SimpleRuleBased",
                "simple_rule_own_category": own_cat,
                "simple_rule_opp_category": opp_cat,
            },
        )

@dataclass(frozen=True)
class StyleProfile:
    name: str
    free_raise_threshold: float
    raise_threshold: float
    minimum_call_equity: float
    strong_raise_probability: float
    medium_call_probability: float
    weak_fold_probability: float
    free_weak_raise_probability: float
    weak_bluff_raise_probability: float


STYLE_PROFILES: dict[str, StyleProfile] = {
    # Very selective; weak holdings are folded frequently.
    "rock": StyleProfile("Rock", 0.78, 0.82, 0.52, 0.40, 0.42, 0.96, 0.01, 0.01),
    # Selective preconditions but more willing to value-raise than Rock.
    "tag": StyleProfile("TAG", 0.68, 0.72, 0.42, 0.62, 0.64, 0.89, 0.04, 0.03),
    # Wider calling/raising ranges and more weak aggression.
    "lag": StyleProfile("LAG", 0.55, 0.58, 0.28, 0.78, 0.72, 0.71, 0.14, 0.10),
    # Calls very widely and raises rarely.
    "calling-station": StyleProfile("CallingStation", 0.82, 0.86, 0.18, 0.06, 0.975, 0.00, 0.02, 0.025),
    # High aggression independent of hand strength; never voluntarily folds.
    "maniac": StyleProfile("Maniac", 0.00, 0.00, 0.00, 0.73, 0.27, 0.00, 0.73, 0.73),
}


class PokerStyleAgent(BaseAgent):
    """Fixed stochastic policy defined by an explicit style profile."""

    def __init__(self, profile: StyleProfile, *, monte_carlo_samples: int = 4096):
        self.profile = profile
        self.name = profile.name
        self.monte_carlo_samples = int(monte_carlo_samples)

    def action_probabilities(self, state, player: int, *, decision_seed: int | None = None) -> PolicyOutput:
        legal = [int(a) for a in state.legal_actions()]
        obs = parse_observation(state, int(player))
        amounts = betting_amounts(state, int(player))
        equity = estimate_visible_equity(
            state,
            int(player),
            samples=self.monte_carlo_samples,
            seed=decision_seed,
        )
        to_call = int(amounts["to_call"])
        pot = max(0, int(obs["pot"]))
        pot_odds = to_call / (pot + to_call) if to_call > 0 else 0.0
        p = self.profile

        if to_call == 0:
            raise_prob = (
                p.strong_raise_probability
                if equity >= p.free_raise_threshold
                else p.free_weak_raise_probability
            )
            policy = {CALL: 1.0 - raise_prob}
            if RAISE in legal:
                policy[RAISE] = raise_prob
            return PolicyOutput(
                normalize_policy(policy, legal),
                {"estimated_equity": equity, "pot_odds": pot_odds, "profile": p.name},
            )

        call_threshold = max(p.minimum_call_equity, pot_odds)

        # Maniac is intentionally non-folding: raise very often when possible,
        # otherwise continue by calling.
        if p.name == "Maniac":
            policy = {CALL: 1.0}
            if RAISE in legal:
                policy = {RAISE: p.strong_raise_probability, CALL: 1.0 - p.strong_raise_probability}
            return PolicyOutput(
                normalize_policy(policy, legal),
                {
                    "estimated_equity": float(equity),
                    "pot_odds": float(pot_odds),
                    "call_threshold": float(call_threshold),
                    "profile": p.name,
                },
            )

        if equity >= p.raise_threshold:
            if RAISE in legal:
                policy = {
                    RAISE: p.strong_raise_probability,
                    CALL: 1.0 - p.strong_raise_probability,
                }
            else:
                policy = {CALL: 1.0}
        elif equity >= call_threshold:
            policy = {
                CALL: p.medium_call_probability,
                FOLD: 1.0 - p.medium_call_probability,
            }
        else:
            raise_prob = p.weak_bluff_raise_probability if RAISE in legal else 0.0
            fold_prob = min(p.weak_fold_probability, 1.0 - raise_prob)
            call_prob = max(0.0, 1.0 - fold_prob - raise_prob)
            policy = {FOLD: fold_prob, CALL: call_prob}
            if RAISE in legal:
                policy[RAISE] = raise_prob

        return PolicyOutput(
            normalize_policy(policy, legal),
            {
                "estimated_equity": float(equity),
                "pot_odds": float(pot_odds),
                "call_threshold": float(call_threshold),
                "profile": p.name,
            },
        )


class RockAgent(PokerStyleAgent):
    def __init__(self, *, monte_carlo_samples: int = 4096):
        super().__init__(STYLE_PROFILES["rock"], monte_carlo_samples=monte_carlo_samples)


class TAGAgent(PokerStyleAgent):
    def __init__(self, *, monte_carlo_samples: int = 4096):
        super().__init__(STYLE_PROFILES["tag"], monte_carlo_samples=monte_carlo_samples)


class LAGAgent(PokerStyleAgent):
    def __init__(self, *, monte_carlo_samples: int = 4096):
        super().__init__(STYLE_PROFILES["lag"], monte_carlo_samples=monte_carlo_samples)


class CallingStationAgent(PokerStyleAgent):
    def __init__(self, *, monte_carlo_samples: int = 4096):
        super().__init__(STYLE_PROFILES["calling-station"], monte_carlo_samples=monte_carlo_samples)


class ManiacAgent(PokerStyleAgent):
    def __init__(self, *, monte_carlo_samples: int = 4096):
        super().__init__(STYLE_PROFILES["maniac"], monte_carlo_samples=monte_carlo_samples)


PRIMARY_OPPONENTS = (
    "random",
    "simple-rule",
    "rock",
    "tag",
    "lag",
    "calling-station",
    "maniac",
)


def build_opponent(name: str, *, monte_carlo_samples: int = 4096) -> BaseAgent:
    key = name.strip().lower().replace("_", "-")
    if key == "random":
        return RandomAgent()
    if key in {"simple-rule", "simplerule", "rule-based", "rulebased"}:
        return SimpleRuleBasedAgent()
    if key == "rock":
        return RockAgent(monte_carlo_samples=monte_carlo_samples)
    if key == "tag":
        return TAGAgent(monte_carlo_samples=monte_carlo_samples)
    if key == "lag":
        return LAGAgent(monte_carlo_samples=monte_carlo_samples)
    if key in {"calling-station", "callingstation", "station"}:
        return CallingStationAgent(monte_carlo_samples=monte_carlo_samples)
    if key == "maniac":
        return ManiacAgent(monte_carlo_samples=monte_carlo_samples)
    raise ValueError(f"Unknown opponent: {name}")
