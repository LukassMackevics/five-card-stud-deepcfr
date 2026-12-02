"""Local Best Response evaluation for the custom OpenSpiel Five-Card Stud.

The heavy game-state reconstruction and check-down rollout logic is implemented
in C++ (pyspiel.five_card_stud_lbr). This module keeps neural-network inference
in PyTorch and orchestrates real sampled evaluation hands.

The implementation follows the one-step Local Best Response idea from:
  V. Lisy and M. Bowling,
  "Equilibrium Approximation Quality of Current No-Limit Poker Bots",
  AAAI 2017 / arXiv:1612.07547.

Important interpretation:
- LBR is a legal poker strategy, so its population expected improvement against
  a policy is a lower bound on the improvement achievable by an exact best
  response.
- A small LBR value does NOT prove that the evaluated policy is near Nash.
- Monte Carlo rollouts are used only for LBR's local decision heuristic and are
  independent from the actual future cards of the evaluated hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pyspiel
import torch
from torch import nn

from open_spiel.python.pytorch import deep_cfr


FOLD = 0
CALL = 1
RAISE = 2


@dataclass(frozen=True)
class EvaluationConfig:
    rollout_samples: int = 256
    exact_enumeration_cap: int = 5000
    start_round: int = 0
    range_epsilon: float = 1e-12


@dataclass
class HandDiagnostics:
    lbr_actions: np.ndarray
    opponent_actions: np.ndarray
    bayes_fallbacks: int
    bayes_updates: int
    lbr_decisions: int

    @classmethod
    def empty(cls) -> "HandDiagnostics":
        return cls(
            lbr_actions=np.zeros(3, dtype=np.int64),
            opponent_actions=np.zeros(3, dtype=np.int64),
            bayes_fallbacks=0,
            bayes_updates=0,
            lbr_decisions=0,
        )

    def to_dict(self) -> dict:
        return {
            "lbr_actions": self.lbr_actions.tolist(),
            "opponent_actions": self.opponent_actions.tolist(),
            "bayes_fallbacks": int(self.bayes_fallbacks),
            "bayes_updates": int(self.bayes_updates),
            "lbr_decisions": int(self.lbr_decisions),
        }


class PolicyAdapter:
    """Minimal interface required by the LBR evaluator."""

    def action_probabilities(self, state) -> Dict[int, float]:
        raise NotImplementedError

    def batch_action_probabilities(
        self,
        information_state_tensors: Sequence[Sequence[float]],
        legal_actions: Sequence[int],
    ) -> np.ndarray:
        """Returns an [N, num_actions] array."""
        raise NotImplementedError


class UniformPolicyAdapter(PolicyAdapter):
    def __init__(self, game):
        self.num_actions = int(game.num_distinct_actions())

    def action_probabilities(self, state) -> Dict[int, float]:
        legal = list(state.legal_actions())
        p = 1.0 / len(legal)
        return {int(a): p for a in legal}

    def batch_action_probabilities(
        self,
        information_state_tensors,
        legal_actions,
    ) -> np.ndarray:
        n = len(information_state_tensors)
        out = np.zeros((n, self.num_actions), dtype=np.float64)
        legal = [int(a) for a in legal_actions]
        if not legal:
            raise ValueError("Policy query has no legal actions.")
        out[:, legal] = 1.0 / len(legal)
        return out


class DeepCFRPolicyAdapter(PolicyAdapter):
    """Loads the DeepCFR average-strategy network and supports batched queries."""

    def __init__(self, game, network: nn.Module, device: str):
        self.game = game
        self.device = torch.device(device)
        self.network = network.to(self.device)
        self.network.eval()
        self.num_actions = int(game.num_distinct_actions())

    @staticmethod
    def _extract_state_dict(payload):
        if (
            isinstance(payload, dict)
            and "policy_network_state_dict" in payload
        ):
            return payload["policy_network_state_dict"]
        if isinstance(payload, dict):
            # Direct torch state_dict snapshots are dict-like and contain
            # tensors as values.
            if payload and all(torch.is_tensor(v) for v in payload.values()):
                return payload
        raise ValueError(
            "Unsupported checkpoint format. Expected either a direct policy "
            "state_dict or a checkpoint containing 'policy_network_state_dict'."
        )

    @staticmethod
    def _infer_architecture(state_dict) -> Tuple[int, Tuple[int, ...], int]:
        linear_weights = []
        for key, value in state_dict.items():
            if key.endswith(".weight") and torch.is_tensor(value) and value.ndim == 2:
                linear_weights.append((key, value))

        if len(linear_weights) < 1:
            raise ValueError("Could not find Linear layer weights in checkpoint.")

        input_size = int(linear_weights[0][1].shape[1])
        output_size = int(linear_weights[-1][1].shape[0])
        hidden_sizes = tuple(int(weight.shape[0]) for _, weight in linear_weights[:-1])
        return input_size, hidden_sizes, output_size

    @classmethod
    def from_checkpoint(
        cls,
        game,
        checkpoint_path: str | Path,
        device: str = "cpu",
        seed: int = 42,
    ) -> "DeepCFRPolicyAdapter":
        checkpoint_path = Path(checkpoint_path)
        payload = torch.load(checkpoint_path, map_location="cpu")
        state_dict = cls._extract_state_dict(payload)
        input_size, hidden_sizes, output_size = cls._infer_architecture(state_dict)

        expected_input = int(np.prod(game.information_state_tensor_shape()))
        expected_output = int(game.num_distinct_actions())
        if input_size != expected_input:
            raise ValueError(
                f"Checkpoint input size {input_size} != game information-state "
                f"size {expected_input}."
            )
        if output_size != expected_output:
            raise ValueError(
                f"Checkpoint output size {output_size} != game action count "
                f"{expected_output}."
            )

        network = deep_cfr.MLP(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            final_activation=nn.Softmax(dim=-1),
            seed=seed,
        )
        network.load_state_dict(state_dict, strict=True)
        return cls(game=game, network=network, device=device)

    @torch.inference_mode()
    def batch_action_probabilities(
        self,
        information_state_tensors,
        legal_actions,
    ) -> np.ndarray:
        x = np.asarray(information_state_tensors, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected a 2-D tensor batch, got shape {x.shape}.")

        if x.shape[0] == 0:
            return np.empty((0, self.num_actions), dtype=np.float64)

        tensor = torch.from_numpy(x).to(self.device)
        raw = self.network(tensor).detach().cpu().numpy().astype(np.float64)

        raw = np.where(np.isfinite(raw), raw, 0.0)
        raw = np.maximum(raw, 0.0)

        mask = np.zeros(self.num_actions, dtype=np.float64)
        legal = [int(a) for a in legal_actions]
        if not legal:
            raise ValueError("Policy query has no legal actions.")
        mask[legal] = 1.0

        raw *= mask[None, :]
        sums = raw.sum(axis=1, keepdims=True)

        bad = sums[:, 0] <= 0.0
        if np.any(~bad):
            raw[~bad] /= sums[~bad]
        if np.any(bad):
            raw[bad] = 0.0
            raw[np.ix_(bad, legal)] = 1.0 / len(legal)

        return raw

    def action_probabilities(self, state) -> Dict[int, float]:
        legal = [int(a) for a in state.legal_actions()]
        x = [state.information_state_tensor()]
        probs = self.batch_action_probabilities(x, legal)[0]
        return {a: float(probs[a]) for a in legal}


def make_cpp_core(config: EvaluationConfig):
    if not hasattr(pyspiel, "five_card_stud_lbr"):
        raise RuntimeError(
            "pyspiel.five_card_stud_lbr is not available. Rebuild pyspiel after "
            "installing the C++ LBR files."
        )

    cpp_cfg = pyspiel.five_card_stud_lbr.Config()
    cpp_cfg.rollout_samples = int(config.rollout_samples)
    cpp_cfg.exact_enumeration_cap = int(config.exact_enumeration_cap)
    cpp_cfg.start_round = int(config.start_round)
    cpp_cfg.range_epsilon = float(config.range_epsilon)
    return pyspiel.five_card_stud_lbr.Core(cpp_cfg)


def _sample_action_from_dict(
    probs: Dict[int, float],
    rng: np.random.Generator,
) -> int:
    actions = np.asarray(list(probs.keys()), dtype=np.int64)
    p = np.asarray([probs[int(a)] for a in actions], dtype=np.float64)
    p = np.where(np.isfinite(p), p, 0.0)
    p = np.maximum(p, 0.0)
    s = float(p.sum())
    if s <= 0.0:
        p[:] = 1.0 / len(p)
    else:
        p /= s
    return int(rng.choice(actions, p=p))


def _sample_chance(state, rng: np.random.Generator) -> int:
    outcomes = state.chance_outcomes()
    actions = np.asarray([int(a) for a, _ in outcomes], dtype=np.int64)
    probs = np.asarray([float(p) for _, p in outcomes], dtype=np.float64)
    probs /= probs.sum()
    return int(rng.choice(actions, p=probs))


def _decision_rollout_seed(hand_seed: int, decision_index: int) -> int:
    # Keep it in uint64 range while separating evaluator-internal rollouts from
    # the RNG stream that drives the real evaluation hand.
    x = (
        int(hand_seed)
        ^ (0x9E3779B97F4A7C15 * (int(decision_index) + 1))
        ^ 0xD1B54A32D192ED03
    )
    return x & ((1 << 64) - 1)


def play_lbr_hand(
    game,
    evaluated_policy: PolicyAdapter,
    lbr_player: int,
    core,
    seed: int,
) -> Tuple[float, HandDiagnostics]:
    """Plays one real hand of LBR vs evaluated_policy.

    The actual opponent private card is used only by the opponent's own policy
    query, exactly as it should be in real play. LBR belief construction never
    reads it as known information; the C++ core replaces that card with each
    feasible counterfactual candidate.
    """
    if lbr_player not in (0, 1):
        raise ValueError("lbr_player must be 0 or 1")

    rng = np.random.default_rng(int(seed))
    state = game.new_initial_state()
    range_probs = None
    diagnostics = HandDiagnostics.empty()
    lbr_decision_index = 0

    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(_sample_chance(state, rng))
            continue

        if range_probs is None:
            range_probs = core.initial_range(state, lbr_player)
        else:
            range_probs = core.mask_and_normalize_range(
                state, lbr_player, range_probs
            )

        current = int(state.current_player())

        if current == lbr_player:
            if core.should_consider_raise(state, lbr_player):
                batch = core.opponent_policy_query_after_lbr_action(
                    state, lbr_player, RAISE, range_probs
                )
                after_raise_probs = evaluated_policy.batch_action_probabilities(
                    batch.information_state_tensors,
                    batch.legal_actions,
                )
                hidden_cards = batch.hidden_cards
            else:
                hidden_cards = []
                after_raise_probs = np.empty(
                    (0, int(game.num_distinct_actions())),
                    dtype=np.float64,
                )

            evaluation = core.evaluate_actions(
                state,
                lbr_player,
                range_probs,
                hidden_cards,
                after_raise_probs,
                _decision_rollout_seed(seed, lbr_decision_index),
            )
            action = int(evaluation.best_action)
            diagnostics.lbr_actions[action] += 1
            diagnostics.lbr_decisions += 1
            lbr_decision_index += 1

        else:
            batch = core.opponent_policy_query(
                state, lbr_player, range_probs
            )
            candidate_probs = evaluated_policy.batch_action_probabilities(
                batch.information_state_tensors,
                batch.legal_actions,
            )

            actual_probs = evaluated_policy.action_probabilities(state)
            action = _sample_action_from_dict(actual_probs, rng)

            update = core.bayes_update(
                state,
                lbr_player,
                range_probs,
                batch.hidden_cards,
                candidate_probs,
                action,
            )
            range_probs = update.range
            diagnostics.bayes_updates += 1
            if update.used_fallback:
                diagnostics.bayes_fallbacks += 1
            diagnostics.opponent_actions[action] += 1

        state.apply_action(action)

    return float(state.returns()[lbr_player]), diagnostics


def play_selfplay_hand(
    game,
    policy: PolicyAdapter,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    state = game.new_initial_state()

    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(_sample_chance(state, rng))
            continue

        probs = policy.action_probabilities(state)
        state.apply_action(_sample_action_from_dict(probs, rng))

    r = state.returns()
    return float(r[0]), float(r[1])


def summarize_samples(samples: np.ndarray) -> dict:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples must be a non-empty 1-D array")

    mean = float(arr.mean())
    if arr.size >= 2:
        std = float(arr.std(ddof=1))
        se = std / np.sqrt(arr.size)
        half = 1.96 * se
    else:
        std = 0.0
        half = 0.0

    return {
        "n": int(arr.size),
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "win_rate": float(np.mean(arr > 0.0)),
        "loss_rate": float(np.mean(arr < 0.0)),
        "draw_rate": float(np.mean(arr == 0.0)),
    }


def bootstrap_lbr_lower_bound(
    delta_p0: np.ndarray,
    delta_p1: np.ndarray,
    *,
    num_bootstrap: int = 1000,
    seed: int = 20260918,
) -> dict:
    """Bootstrap CI for sampled LBR-NashConv/exploitability lower-bound scores."""
    d0 = np.asarray(delta_p0, dtype=np.float64)
    d1 = np.asarray(delta_p1, dtype=np.float64)
    if d0.shape != d1.shape or d0.ndim != 1 or d0.size == 0:
        raise ValueError("delta arrays must be equal-length non-empty 1-D arrays")

    point_nashconv = max(0.0, float(d0.mean())) + max(0.0, float(d1.mean()))
    point_exploitability = point_nashconv / 2.0

    if num_bootstrap <= 0 or d0.size == 1:
        return {
            "lbr_nashconv_lower_bound": point_nashconv,
            "lbr_exploitability_lower_bound": point_exploitability,
            "bootstrap_samples": 0,
            "nashconv_ci95_low": point_nashconv,
            "nashconv_ci95_high": point_nashconv,
            "exploitability_ci95_low": point_exploitability,
            "exploitability_ci95_high": point_exploitability,
        }

    rng = np.random.default_rng(seed)
    nc = np.empty(num_bootstrap, dtype=np.float64)
    n = d0.size
    for b in range(num_bootstrap):
        idx = rng.integers(0, n, size=n)
        nc[b] = max(0.0, float(d0[idx].mean())) + max(
            0.0, float(d1[idx].mean())
        )

    lo, hi = np.percentile(nc, [2.5, 97.5])
    return {
        "lbr_nashconv_lower_bound": point_nashconv,
        "lbr_exploitability_lower_bound": point_exploitability,
        "bootstrap_samples": int(num_bootstrap),
        "nashconv_ci95_low": float(lo),
        "nashconv_ci95_high": float(hi),
        "exploitability_ci95_low": float(lo / 2.0),
        "exploitability_ci95_high": float(hi / 2.0),
    }
