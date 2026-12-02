from __future__ import annotations

"""Inference wrapper for the frozen DeepCFR average-policy network."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from open_spiel.python.pytorch import deep_cfr

from agents.common import BaseAgent, PolicyOutput, normalize_policy


class DeepCFRAgent(BaseAgent):
    """Frozen stochastic DeepCFR blueprint.

    The exported network already ends in Softmax.  Illegal actions are masked,
    the remaining probabilities are renormalized, and the evaluator/GUI samples
    from that legal distribution.  Argmax is deliberately not used.
    """

    name = "DeepCFR"

    def __init__(self, model_path: str | Path, device: str = "cpu"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)

        payload = torch.load(self.model_path, map_location="cpu", weights_only=False)
        required = {
            "policy_network_layers",
            "policy_network_state_dict",
            "num_distinct_actions",
            "information_state_size",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")

        self.game_name = str(payload.get("game_name", ""))
        self.input_size = int(payload["information_state_size"])
        self.num_actions = int(payload["num_distinct_actions"])
        self.hidden_layers = list(payload["policy_network_layers"])

        self.model = deep_cfr.MLP(
            self.input_size,
            self.hidden_layers,
            self.num_actions,
            nn.Softmax(dim=-1),
        ).to(self.device)
        self.model.load_state_dict(payload["policy_network_state_dict"])
        self.model.eval()
        self._cache: dict[tuple[int, str], dict[int, float]] = {}

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    @torch.inference_mode()
    def action_probabilities(
        self,
        state,
        player: int,
        *,
        decision_seed: int | None = None,
    ) -> PolicyOutput:
        del decision_seed
        player = int(player)
        legal = [int(a) for a in state.legal_actions() if 0 <= int(a) < self.num_actions]
        if not legal:
            raise RuntimeError("No legal player actions.")

        key = (player, state.information_state_string(player))
        if key in self._cache:
            return PolicyOutput(dict(self._cache[key]), {"source": "blueprint_cache"})

        info = np.asarray(state.information_state_tensor(player), dtype=np.float32)
        if info.size != self.input_size:
            raise ValueError(
                f"Information-state size mismatch: checkpoint={self.input_size}, state={info.size}"
            )

        x = torch.from_numpy(info).to(self.device).unsqueeze(0)
        raw = self.model(x).squeeze(0).detach().cpu().numpy().astype(np.float64)
        raw = np.where(np.isfinite(raw), raw, 0.0)
        policy = normalize_policy({a: float(raw[a]) for a in legal}, legal)
        self._cache[key] = dict(policy)
        return PolicyOutput(policy, {"source": "blueprint"})

    # Internal alias used by online refinement code.
    def probs(self, state, player: int | None = None) -> dict[int, float]:
        if player is None:
            player = int(state.current_player())
        return self.action_probabilities(state, int(player)).probs
