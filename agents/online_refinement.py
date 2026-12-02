from __future__ import annotations

"""Online R3/R4 refinement used by the Hybrid agent.

The implementation is a cleaned version of the code used in the exploratory
Hybrid experiments.  It deliberately does *not* implement safe subgame solving
or claim Nash/exploitability guarantees.  It performs:

- opponent hidden-card range inference from the frozen DeepCFR blueprint;
- R3 Monte Carlo action-value rollouts under that inferred range;
- exact R4 action-value enumeration over the inferred range;
- softmax conversion of action values and blending with the blueprint policy.
"""

from dataclasses import dataclass
import math
import re
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from agents.common import FOLD, CALL, RAISE, normalize_policy

DECK_SIZE = 24


@dataclass(frozen=True)
class OnlineRefinementConfig:
    range_strength: float = 0.0
    range_temperature: float = 0.75
    action_floor: float = 0.02
    online_temperature: float = 0.50
    lambda3: float = 0.70
    lambda4: float = 0.90
    mc_budget: int = 2048


def parse_round(state, player: Optional[int] = None) -> int:
    if player is None:
        current = int(state.current_player())
        player = current if current in (0, 1) else 0
    match = re.search(r"\[Round=(\d+)\]", state.observation_string(int(player)))
    if not match:
        raise RuntimeError("Could not parse betting round from observation string.")
    return int(match.group(1))


def softmax_q(q_values: Dict[int, float], temperature: float) -> Dict[int, float]:
    if not q_values:
        return {}
    actions = list(q_values)
    values = np.asarray([q_values[a] for a in actions], dtype=np.float64)
    values /= max(float(temperature), 1e-9)
    values -= values.max()
    ex = np.exp(values)
    ex /= ex.sum()
    return {a: float(p) for a, p in zip(actions, ex)}


def blend_probs(
    blueprint: Dict[int, float],
    online: Dict[int, float],
    lam: float,
    legal: Sequence[int],
) -> Dict[int, float]:
    base = normalize_policy(blueprint, legal)
    refined = normalize_policy(online, legal)
    lam = min(1.0, max(0.0, float(lam)))
    return normalize_policy(
        {a: (1.0 - lam) * base[a] + lam * refined[a] for a in legal},
        legal,
    )


def l1_distance(p: Dict[int, float], q: Dict[int, float], legal: Sequence[int]) -> float:
    return float(sum(abs(float(p.get(a, 0.0)) - float(q.get(a, 0.0))) for a in legal))


def argmax_action(policy: Dict[int, float]) -> int:
    return int(max(policy, key=lambda a: (float(policy[a]), -int(a))))


def _legal_actions(state) -> list[int]:
    if state.is_chance_node():
        return [int(a) for a, _ in state.chance_outcomes()]
    return [int(a) for a in state.legal_actions()]


def replay_history(game, history, hidden_pair: Optional[Tuple[int, int]] = None):
    """Recreate a state, optionally replacing the two hidden-card chance actions."""
    state = game.new_initial_state()
    chance_index = 0
    for original in history:
        action = int(original)
        if state.is_chance_node():
            if hidden_pair is not None and chance_index == 0:
                action = int(hidden_pair[0])
            elif hidden_pair is not None and chance_index == 1:
                action = int(hidden_pair[1])
            chance_index += 1
        legal = _legal_actions(state)
        if action not in legal:
            raise RuntimeError(
                f"Illegal replay action={action}, legal={legal}, chance_index={chance_index}"
            )
        state.apply_action(action)
    return state


def chance_deals(game, history) -> list[int]:
    state = game.new_initial_state()
    deals: list[int] = []
    for action in history:
        if state.is_chance_node():
            deals.append(int(action))
        state.apply_action(int(action))
    return deals


def actual_hidden_pair(game, history) -> tuple[int, int]:
    deals = chance_deals(game, history)
    if len(deals) < 2:
        raise RuntimeError("R3/R4 refinement requested before hidden cards were dealt.")
    return int(deals[0]), int(deals[1])


def public_cards(game, history) -> list[int]:
    return [int(x) for x in chance_deals(game, history)[2:]]


def masked_public_history(game, history) -> tuple[int, ...]:
    state = game.new_initial_state()
    chance_index = 0
    out: list[int] = []
    for original in history:
        action = int(original)
        if state.is_chance_node():
            # Hide both private first cards in cache/range keys.
            out.append(-100 - chance_index if chance_index < 2 else action)
            chance_index += 1
        else:
            out.append(action)
        state.apply_action(action)
    return tuple(out)


def log_action_likelihood(
    game,
    blueprint,
    history,
    hidden_pair: tuple[int, int],
    players: Sequence[int],
    action_floor: float,
) -> float:
    """Likelihood of observed betting actions under a hypothetical hidden-card pair."""
    state = game.new_initial_state()
    chance_index = 0
    wanted = {int(p) for p in players}
    log_probability = 0.0

    for original in history:
        if state.is_chance_node():
            action = int(hidden_pair[chance_index]) if chance_index < 2 else int(original)
            chance_index += 1
        else:
            player = int(state.current_player())
            action = int(original)
            if player in wanted:
                probability = float(blueprint.probs(state, player).get(action, 0.0))
                log_probability += math.log(max(probability, float(action_floor)))

        if action not in _legal_actions(state):
            return -math.inf
        state.apply_action(action)

    return float(log_probability)


def tempered_weights(
    log_likelihoods: Sequence[float],
    strength: float,
    temperature: float,
) -> np.ndarray:
    if not log_likelihoods:
        return np.asarray([], dtype=np.float64)
    if float(strength) <= 0:
        return np.ones(len(log_likelihoods), dtype=np.float64) / len(log_likelihoods)

    x = np.asarray(log_likelihoods, dtype=np.float64)
    x *= float(strength) / max(float(temperature), 1e-9)
    finite = np.isfinite(x)
    if not finite.any():
        return np.ones(len(log_likelihoods), dtype=np.float64) / len(log_likelihoods)

    maximum = float(np.max(x[finite]))
    weights = np.where(finite, np.exp(x - maximum), 0.0)
    total = float(weights.sum())
    return weights / total if total > 0 else np.ones(len(x), dtype=np.float64) / len(x)


def opponent_range(game, blueprint, history, hero: int, cfg: OnlineRefinementConfig):
    """Infer a probability distribution over the opponent's possible hidden card.

    The actual opponent hidden card is never used as evidence.  Only the hero's
    own hidden card, public cards, and observed opponent betting actions affect
    the inferred distribution.
    """

    hidden0, hidden1 = actual_hidden_pair(game, history)
    hero = int(hero)
    opponent = 1 - hero
    hero_hidden = (hidden0, hidden1)[hero]

    blocked = set(public_cards(game, history))
    blocked.add(hero_hidden)
    candidates = [card for card in range(DECK_SIZE) if card not in blocked]

    # Uniform range: no Bayesian likelihood calculations required.
    if cfg.range_strength <= 0.0:
        n = len(candidates)
        if n == 0:
            raise RuntimeError("No legal opponent hidden cards.")

        weights = np.full(n, 1.0 / n, dtype=np.float64)
        return candidates, weights

    logs: list[float] = []
    for candidate in candidates:
        hypothetical = [hidden0, hidden1]
        hypothetical[hero] = hero_hidden
        hypothetical[opponent] = int(candidate)
        logs.append(
            log_action_likelihood(
                game,
                blueprint,
                history,
                (int(hypothetical[0]), int(hypothetical[1])),
                [opponent],
                cfg.action_floor,
            )
        )

    weights = tempered_weights(logs, cfg.range_strength, cfg.range_temperature)
    return candidates, weights


def full_state_for_opponent_hidden(game, history, hero: int, opponent_hidden: int):
    hidden = list(actual_hidden_pair(game, history))
    hidden[1 - int(hero)] = int(opponent_hidden)
    return replay_history(game, history, (int(hidden[0]), int(hidden[1])))


def exact_value(state, hero: int, blueprint, memo: dict | None = None) -> float:
    """Exact expected value under blueprint continuation from ``state``."""
    if memo is None:
        memo = {}
    key = (int(hero), tuple(int(a) for a in state.history()))
    if key in memo:
        return float(memo[key])
    if state.is_terminal():
        value = float(state.returns()[int(hero)])
        memo[key] = value
        return value
    if state.is_chance_node():
        value = sum(
            float(probability) * exact_value(state.child(int(action)), hero, blueprint, memo)
            for action, probability in state.chance_outcomes()
        )
        memo[key] = float(value)
        return float(value)

    player = int(state.current_player())
    policy = blueprint.probs(state, player)
    value = sum(
        float(probability) * exact_value(state.child(int(action)), hero, blueprint, memo)
        for action, probability in policy.items()
    )
    memo[key] = float(value)
    return float(value)


def exact_action_values_conditioned(
    game,
    blueprint,
    history,
    hero: int,
    cfg: OnlineRefinementConfig,
) -> Dict[int, float]:
    root = replay_history(game, history)
    legal = [int(a) for a in root.legal_actions()]
    candidates, weights = opponent_range(game, blueprint, history, int(hero), cfg)
    q_values = {a: 0.0 for a in legal}
    memo: dict = {}

    for opponent_hidden, weight in zip(candidates, weights):
        state = full_state_for_opponent_hidden(
            game, history, int(hero), int(opponent_hidden)
        )
        for action in legal:
            q_values[action] += float(weight) * exact_value(
                state.child(int(action)), int(hero), blueprint, memo
            )
    return q_values


def r4_exact_hybrid_probs(
    game,
    blueprint,
    state,
    hero: int,
    cfg: OnlineRefinementConfig,
    cache: dict | None = None,
) -> Dict[int, float]:
    if cache is None:
        cache = {}
    history = tuple(int(a) for a in state.history())
    hidden_pair = actual_hidden_pair(game, history)
    key = (int(hero), masked_public_history(game, history), int(hidden_pair[int(hero)]))
    if key in cache:
        return dict(cache[key])

    q_values = exact_action_values_conditioned(
        game, blueprint, history, int(hero), cfg
    )
    legal = list(q_values)
    online = softmax_q(q_values, cfg.online_temperature)
    base = blueprint.probs(state, int(hero))
    deployed = blend_probs(base, online, cfg.lambda4, legal)
    cache[key] = dict(deployed)
    return deployed


def sample_from_probs(rng: np.random.Generator, probs: Dict[int, float]) -> int:
    actions = list(probs)
    values = np.asarray([probs[a] for a in actions], dtype=np.float64)
    values /= values.sum()
    return int(rng.choice(actions, p=values))


def mc_rollout_once(
    game,
    blueprint,
    history,
    hero: int,
    forced_action: int,
    cfg: OnlineRefinementConfig,
    seed: int,
    *,
    range_cache: dict | None = None,
    r4_cache: dict | None = None,
) -> float:
    """One R3 rollout with Hybrid-R4 continuation for the hero on the last round."""

    range_cache = {} if range_cache is None else range_cache
    r4_cache = {} if r4_cache is None else r4_cache
    history = tuple(int(a) for a in history)
    hidden_pair = actual_hidden_pair(game, history)
    key = (
        int(hero),
        masked_public_history(game, history),
        int(hidden_pair[int(hero)]),
    )

    if key not in range_cache:
        range_cache[key] = opponent_range(game, blueprint, history, int(hero), cfg)
    candidates, weights = range_cache[key]

    rng = np.random.default_rng(int(seed))
    index = int(rng.choice(len(candidates), p=weights))
    state = full_state_for_opponent_hidden(
        game, history, int(hero), int(candidates[index])
    )
    state.apply_action(int(forced_action))

    while not state.is_terminal():
        if state.is_chance_node():
            outcomes = state.chance_outcomes()
            actions = [int(a) for a, _ in outcomes]
            probabilities = np.asarray([float(p) for _, p in outcomes], dtype=np.float64)
            probabilities /= probabilities.sum()
            state.apply_action(int(rng.choice(actions, p=probabilities)))
            continue

        player = int(state.current_player())
        if player == int(hero) and parse_round(state, int(hero)) == 3:
            policy = r4_exact_hybrid_probs(
                game, blueprint, state, int(hero), cfg, r4_cache
            )
        else:
            policy = blueprint.probs(state, player)
        state.apply_action(sample_from_probs(rng, policy))

    return float(state.returns()[int(hero)])
