#!/usr/bin/env python3
"""
72-hour DeepCFR training for the custom heads-up 24-card Five-Card Stud game.

This version intentionally uses the SAME core DeepCFR parameter set as the
earlier successful 12-hour experiment, but keeps the stronger 3-day
engineering: exact node counting, full crash-resume recovery, self-describing
policy export, denser LBR monitoring, and final robust LBR evaluation.

12-hour-style parameter set:

  advantage network       64 x 64 x 64
  traversals / player     1500
  advantage SGD steps     750
  advantage LR            1e-3
  advantage batch         2048
  advantage grad clip     5.0   (matches the old 12 h implementation)
  policy network          64 x 64 x 64
  policy SGD steps        5000
  policy LR               1e-3
  policy batch            2048
  policy grad clip        5.0   (matches the old 12 h implementation)
  reservoir capacity      1,000,000
  traversal workers       8

Important semantics
-------------------
* The 72 h budget is ACTIVE DEEPCFR TRAINING TIME by default.
  Periodic LBR evaluation, average-policy fitting and disk recovery saves do
  not consume that 72 h. Therefore real wall-clock runtime is somewhat longer.
* The average-policy network is NOT used by DeepCFR regret traversals. It is fit
  from the strategy reservoir only for evaluation/export snapshots.
* The exported policy is stochastic. Future agent-vs-agent and human GUI play
  should sample actions from its legal-action probability distribution rather
  than use argmax.
* LBR is an exploitability LOWER-BOUND estimator, not exact exploitability.

Crash recovery
--------------
A full resumable state is saved every 6 active training hours by default.
It contains:
  - both advantage networks,
  - average-policy network,
  - all three reservoir buffers,
  - DeepCFR iteration,
  - node counters,
  - RNG states,
  - elapsed active training time.

Two rotating recovery slots are used. Once reservoirs are full, each slot is
roughly several GB. The two-slot scheme keeps one older valid copy while a new
copy is written.

Normal run:
    cd ~/five-card-stud-deepcfr
    source .venv/bin/activate
    bash scripts/run_deepcfr.sh --workers 8

Monitor from another terminal:
    cd ~/five-card-stud-deepcfr
    source .venv/bin/activate
    python training/monitor_training.py --run-dir runs/<run_directory>

Resume after a crash/restart:
    bash scripts/run_deepcfr.sh \
        --resume runs/<run_directory>

Extend a resumed run from 72 h to 168 h:
    bash scripts/run_deepcfr.sh \
        --resume runs/<run_directory> \
        --hours 168

The final inference-ready model is:
    <run>/exports/final_policy.pt
"""

from __future__ import annotations

# Set these before importing numpy/torch so traversal subprocesses do not create
# nested BLAS/OpenMP thread pools.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import multiprocessing as mp
import platform
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pyspiel
import torch

try:
    import psutil
    HAVE_PSUTIL = True
except ImportError:
    HAVE_PSUTIL = False

from open_spiel.python.pytorch import deep_cfr


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class Config:
    game_name: str = (
        "five_card_stud("
        "players=2,ante=1,first_bet=2,second_bet=4,"
        "starting_stack=100,max_raises=3)"
    )

    # ACTIVE DeepCFR training budget. Evaluation/checkpoint I/O is excluded.
    target_training_hours: float = 72.0

    # SAME core parameter set as the earlier 12 h experiment.
    # The old custom deep_cfr.py used grad clipping at 5.0 internally, so this
    # robust trainer makes that explicit rather than silently changing it.
    num_traversals: int = 1500
    advantage_network_layers: tuple[int, ...] = (64, 64, 64)
    advantage_network_train_steps: int = 750
    advantage_learning_rate: float = 1e-3
    batch_size_advantage: int = 2048
    advantage_gradient_clip: float = 5.0

    # Average-strategy approximator. This network is fit only for
    # evaluation/export; it does not drive regret traversals.
    policy_network_layers: tuple[int, ...] = (64, 64, 64)
    policy_network_train_steps: int = 5000
    policy_learning_rate: float = 1e-3
    batch_size_strategy: int = 2048
    policy_gradient_clip: float = 5.0

    memory_capacity: int = 1_000_000
    reinitialize_advantage_networks: bool = True

    traversal_workers: int = 8
    mp_context: str = "spawn"

    # LBR schedule: preserve the dense early shape of the old 12 h graph,
    # then continue more sparsely to 72 h. A separate t=0 untrained-network
    # baseline is evaluated before training; the final 72 h point is evaluated
    # after model export with many more hands.
    lbr_milestones_training_hours: tuple[float, ...] = (
        2.0, 4.0, 6.0, 8.0, 10.0, 12.0,
        24.0, 36.0, 48.0, 60.0,
    )
    # 1000 instead of the old 300 hands/seat makes the live curve much easier
    # to interpret while adding little overhead over a 72 h run.
    lbr_hands_periodic: int = 1000
    lbr_hands_final: int = 1000
    lbr_rollouts: int = 4096
    lbr_exact_cap: int = 100000
    lbr_workers: int = 16
    lbr_bootstrap_periodic: int = 1000
    lbr_bootstrap_final: int = 1000
    lbr_seed: int = 424242
    final_lbr_start_rounds: tuple[int, ...] = (0,)

    # Full recovery state. Two rotating slots are kept.
    recovery_every_training_hours: float = 6.0
    recovery_keep_slots: int = 2

    # Small network-only checkpoint is cheap and useful for diagnostics, but is
    # NOT sufficient for exact training resume because reservoirs are omitted.
    network_checkpoint_every_iterations: int = 10

    seed: int = 42
    heartbeat_seconds: int = 120
    recent_iteration_window: int = 5
    run_name: str = "deepcfr_final_72h"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()
SCHEMA_VERSION = 2


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def atomic_json(path: Path, obj) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append_csv(path: Path, fieldnames: list[str], row: dict) -> None:
    ensure_dir(path.parent)
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Linear/LayerNorm layers used here are normally deterministic anyway,
        # but make the intention explicit.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cpu_state_dict(model) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def buf_len(buffer) -> int:
    return 0 if buffer is None else int(len(buffer))


def rss_mb() -> float:
    if not HAVE_PSUTIL:
        return -1.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def gpu_stats() -> dict:
    if not torch.cuda.is_available():
        return {
            "gpu_alloc_mb": 0.0,
            "gpu_reserved_mb": 0.0,
            "gpu_peak_mb": 0.0,
        }
    return {
        "gpu_alloc_mb": torch.cuda.memory_allocated() / (1024 ** 2),
        "gpu_reserved_mb": torch.cuda.memory_reserved() / (1024 ** 2),
        "gpu_peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
    }


def move_optimizer_state_to_device(optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def torch_load_full(path: Path, *, map_location="cpu"):
    """Load trusted local recovery files across PyTorch default changes."""
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        # Older PyTorch versions do not expose the weights_only keyword.
        return torch.load(path, map_location=map_location)


class PreserveRNG:
    """Evaluation must not alter the subsequent DeepCFR training trajectory."""

    def __enter__(self):
        self.py = random.getstate()
        self.np = np.random.get_state()
        self.torch = torch.get_rng_state()
        self.cuda = (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
        return self

    def __exit__(self, exc_type, exc, tb):
        random.setstate(self.py)
        np.random.set_state(self.np)
        torch.set_rng_state(self.torch)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)


# =============================================================================
# EXACT DEEPCFR NODE ACCOUNTING + TUNABLE CLIPPING
# =============================================================================

NODE_COUNTER_KEYS = (
    "total_nodes_visited",
    "total_terminal_nodes",
    "total_chance_nodes",
    "total_player_nodes",
)


def zero_node_counts() -> dict[str, int]:
    return {key: 0 for key in NODE_COUNTER_KEYS}


def add_node_counts(dst: dict[str, int], src: dict[str, int]) -> None:
    for key in NODE_COUNTER_KEYS:
        dst[key] += int(src.get(key, 0))


def diff_node_counts(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {
        key: int(after.get(key, 0)) - int(before.get(key, 0))
        for key in NODE_COUNTER_KEYS
    }


def _buffer_to_list(buffer):
    if buffer is None or len(buffer) == 0:
        return []
    return [buffer[i] for i in range(len(buffer))]


def _load_game_for_worker(game_name: str, game_params: dict):
    return (
        pyspiel.load_game(game_name, game_params)
        if game_params
        else pyspiel.load_game(game_name)
    )


class TunableNodeCountingDeepCFRSolver(deep_cfr.DeepCFRSolver):
    """Current custom DeepCFR + exact traversal-node counts + tuned grad clips."""

    def __init__(
        self,
        *args,
        advantage_gradient_clip: float = 1.0,
        policy_gradient_clip: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._advantage_gradient_clip = float(advantage_gradient_clip)
        self._policy_gradient_clip = float(policy_gradient_clip)
        self._node_counts = zero_node_counts()

    @property
    def node_counts(self) -> dict[str, int]:
        return dict(self._node_counts)

    def _traverse_game_tree(self, state, player):
        self._node_counts["total_nodes_visited"] += 1
        if state.is_terminal():
            self._node_counts["total_terminal_nodes"] += 1
        elif state.is_chance_node():
            self._node_counts["total_chance_nodes"] += 1
        else:
            self._node_counts["total_player_nodes"] += 1

        # The base implementation recursively calls self._traverse_game_tree,
        # therefore every recursive visit is counted.
        return super()._traverse_game_tree(state, player)

    def _learn_advantage_network(self, player):
        memory = self._advantage_memories[player]
        if memory is None:
            return None

        loss_advantages = None

        for _ in range(self._advantage_network_train_steps):
            if self._batch_size_advantage:
                if self._batch_size_advantage > len(memory):
                    return None
                samples = memory.sample(self._batch_size_advantage)
            else:
                memory.shuffle()
                samples = deep_cfr._slice_buffer_experience(memory)
                if samples is None:
                    return None

            if len(samples.info_state) == 0:
                return None

            if not np.isfinite(samples.info_state).all():
                raise ValueError("NaN/Inf in advantage samples.info_state")
            if not np.isfinite(samples.advantage).all():
                raise ValueError("NaN/Inf in advantage samples.advantage")
            if not np.isfinite(samples.iteration).all():
                raise ValueError("NaN/Inf in advantage samples.iteration")

            optimizer = self._optimizer_advantages[player]
            optimizer.zero_grad()

            iteration_weight = torch.tensor(
                samples.iteration,
                dtype=torch.float32,
                device=self._device,
            ).sqrt()

            prediction = self._advantage_networks[player](
                torch.tensor(
                    samples.info_state,
                    dtype=torch.float32,
                    device=self._device,
                )
            )
            target = torch.tensor(
                samples.advantage,
                dtype=torch.float32,
                device=self._device,
            )

            # Same LCFR-style weighting as the current custom DeepCFR:
            # MSE(sqrt(t)*prediction, sqrt(t)*target) = t*MSE(...).
            loss_advantages = self._loss_advantages(
                iteration_weight * prediction,
                iteration_weight * target,
            )

            if not torch.isfinite(loss_advantages):
                raise ValueError(
                    f"Non-finite advantage loss P{player}: "
                    f"{loss_advantages.detach().cpu().item()}"
                )

            loss_advantages.backward()
            torch.nn.utils.clip_grad_norm_(
                self._advantage_networks[player].parameters(),
                max_norm=self._advantage_gradient_clip,
            )
            optimizer.step()

        return (
            None
            if loss_advantages is None
            else float(loss_advantages.detach().cpu().item())
        )

    def _learn_strategy_network(self):
        memory = self._strategy_memories
        if memory is None:
            return None

        loss_strategy = None

        for _ in range(self._policy_network_train_steps):
            if self._batch_size_strategy:
                if self._batch_size_strategy > len(memory):
                    return None
                samples = memory.sample(self._batch_size_strategy)
            else:
                memory.shuffle()
                samples = deep_cfr._slice_buffer_experience(memory)
                if samples is None:
                    return None

            if len(samples.info_state) == 0:
                return None

            if not np.isfinite(samples.info_state).all():
                raise ValueError("NaN/Inf in strategy samples.info_state")
            if not np.isfinite(samples.strategy_action_probs).all():
                raise ValueError(
                    "NaN/Inf in strategy samples.strategy_action_probs"
                )
            if not np.isfinite(samples.iteration).all():
                raise ValueError("NaN/Inf in strategy samples.iteration")

            self._optimizer_policy.zero_grad()

            iteration_weight = torch.tensor(
                samples.iteration,
                dtype=torch.float32,
                device=self._device,
            ).sqrt()

            prediction = self._policy_network(
                torch.tensor(
                    samples.info_state,
                    dtype=torch.float32,
                    device=self._device,
                )
            )
            target = torch.tensor(
                samples.strategy_action_probs,
                dtype=torch.float32,
                device=self._device,
            ).squeeze()

            loss_strategy = self._loss_policy(
                iteration_weight * prediction,
                iteration_weight * target,
            )

            if not torch.isfinite(loss_strategy):
                raise ValueError(
                    "Non-finite policy loss: "
                    f"{loss_strategy.detach().cpu().item()}"
                )

            loss_strategy.backward()
            torch.nn.utils.clip_grad_norm_(
                self._policy_network.parameters(),
                max_norm=self._policy_gradient_clip,
            )
            self._optimizer_policy.step()

        return (
            None
            if loss_strategy is None
            else float(loss_strategy.detach().cpu().item())
        )


def _counting_worker_collect_traversals(args):
    """CPU traversal worker returning samples + exact visited-node counts."""

    (
        game_name,
        game_params,
        player,
        traversal_count,
        solver_kwargs,
        iteration,
        policy_state_dict,
        advantage_state_dicts,
        seed,
    ) = args

    # Parent owns CUDA. Workers do inference/traversals on CPU only.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    np.random.seed(seed)
    torch.manual_seed(seed)

    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    game = _load_game_for_worker(game_name, game_params)

    worker_solver = TunableNodeCountingDeepCFRSolver(
        game=game,
        policy_network_layers=solver_kwargs["policy_network_layers"],
        advantage_network_layers=solver_kwargs["advantage_network_layers"],
        num_iterations=1,
        num_traversals=1,
        learning_rate=solver_kwargs["learning_rate"],
        batch_size_advantage=solver_kwargs["batch_size_advantage"],
        batch_size_strategy=solver_kwargs["batch_size_strategy"],
        memory_capacity=solver_kwargs["memory_capacity"],
        policy_network_train_steps=1,
        advantage_network_train_steps=1,
        reinitialize_advantage_networks=False,
        device="cpu",
        seed=seed,
        print_nash_convs=False,
        traversal_workers=1,
        mp_context="spawn",
        game_name=game_name,
        game_params=game_params,
        advantage_gradient_clip=solver_kwargs["advantage_gradient_clip"],
        policy_gradient_clip=solver_kwargs["policy_gradient_clip"],
    )
    worker_solver._iteration = int(iteration)

    worker_solver._policy_network.load_state_dict(policy_state_dict)
    worker_solver._policy_network.eval()

    for p in range(worker_solver._num_players):
        worker_solver._advantage_networks[p].load_state_dict(
            advantage_state_dicts[p]
        )
        worker_solver._advantage_networks[p].eval()

    for _ in range(traversal_count):
        worker_solver._traverse_game_tree(worker_solver._root_node, player)

    return (
        _buffer_to_list(worker_solver._advantage_memories[player]),
        _buffer_to_list(worker_solver._strategy_memories),
        worker_solver.node_counts,
    )


class TrainingSolver(TunableNodeCountingDeepCFRSolver):
    """One-complete-CFR-iteration controller matching DeepCFR.solve() order."""

    def _collect_traversals_counted(self, player: int) -> dict[str, int]:
        if self._traversal_workers <= 1 or self._num_traversals <= 1:
            before = self.node_counts
            for _ in range(self._num_traversals):
                self._traverse_game_tree(self._root_node, player)
            return diff_node_counts(self.node_counts, before)

        worker_count = min(self._traversal_workers, self._num_traversals)
        base = self._num_traversals // worker_count
        remainder = self._num_traversals % worker_count
        counts = [
            base + (1 if i < remainder else 0)
            for i in range(worker_count)
        ]

        solver_kwargs = {
            "policy_network_layers": self._policy_network_layers,
            "advantage_network_layers": self._advantage_network_layers,
            "learning_rate": self._learning_rate,
            "batch_size_advantage": self._batch_size_advantage,
            "batch_size_strategy": self._batch_size_strategy,
            "memory_capacity": max(
                1024, self._memory_capacity // worker_count
            ),
            "advantage_gradient_clip": self._advantage_gradient_clip,
            "policy_gradient_clip": self._policy_gradient_clip,
        }

        policy_state_dict = cpu_state_dict(self._policy_network)
        advantage_state_dicts = [
            cpu_state_dict(net) for net in self._advantage_networks
        ]

        base_seed = (
            self._seed
            + self._iteration * 10000
            + player * 1000
        )

        worker_args = []
        for worker_id, traversal_count in enumerate(counts):
            worker_args.append(
                (
                    self._game_name,
                    self._game_params,
                    player,
                    traversal_count,
                    solver_kwargs,
                    self._iteration,
                    policy_state_dict,
                    advantage_state_dicts,
                    base_seed + worker_id,
                )
            )

        ctx = mp.get_context(self._mp_context)
        with ctx.Pool(processes=worker_count) as pool:
            results = pool.map(
                _counting_worker_collect_traversals,
                worker_args,
            )

        call_counts = zero_node_counts()

        # pool.map preserves worker_args order, making parent reservoir insertion
        # deterministic for a fixed NumPy RNG state.
        for advantage_samples, strategy_samples, worker_counts in results:
            self._append_many_advantage_samples(
                player, advantage_samples
            )
            self._append_many_strategy_samples(strategy_samples)
            add_node_counts(call_counts, worker_counts)
            add_node_counts(self._node_counts, worker_counts)

        return call_counts

    def train_one_complete_iteration(self) -> dict:
        adv_before = [
            buf_len(buffer)
            for buffer in self._advantage_memories
        ]
        strategy_before = buf_len(self._strategy_memories)

        losses = []
        collection_seconds = []
        training_seconds = []
        nodes_by_player = []

        # Preserve the exact custom solve() order:
        # P0 collect -> P0 reset/train -> P1 collect -> P1 reset/train.
        for player in range(self._num_players):
            t0 = time.perf_counter()
            counts = self._collect_traversals_counted(player)
            collection_seconds.append(time.perf_counter() - t0)
            nodes_by_player.append(counts)

            if self._reinitialize_advantage_networks:
                self._reinitialize_advantage_network(player)

            t1 = time.perf_counter()
            losses.append(self._learn_advantage_network(player))
            training_seconds.append(time.perf_counter() - t1)

        self._iteration += 1

        adv_after = [
            buf_len(buffer)
            for buffer in self._advantage_memories
        ]
        strategy_after = buf_len(self._strategy_memories)

        p0 = (
            nodes_by_player[0]
            if len(nodes_by_player) > 0
            else zero_node_counts()
        )
        p1 = (
            nodes_by_player[1]
            if len(nodes_by_player) > 1
            else zero_node_counts()
        )
        iteration_nodes = {
            key: p0[key] + p1[key]
            for key in NODE_COUNTER_KEYS
        }

        if iteration_nodes["total_nodes_visited"] != (
            iteration_nodes["total_terminal_nodes"]
            + iteration_nodes["total_chance_nodes"]
            + iteration_nodes["total_player_nodes"]
        ):
            raise RuntimeError(
                "Node-counter consistency failure in CFR iteration."
            )

        cumulative = self.node_counts

        return {
            "adv_loss_p0": losses[0],
            "adv_loss_p1": losses[1],
            "collect_p0_s": collection_seconds[0],
            "collect_p1_s": collection_seconds[1],
            "adv_train_p0_s": training_seconds[0],
            "adv_train_p1_s": training_seconds[1],
            "adv_added_p0": adv_after[0] - adv_before[0],
            "adv_added_p1": adv_after[1] - adv_before[1],
            "strategy_added": strategy_after - strategy_before,
            "adv_buffer_p0": adv_after[0],
            "adv_buffer_p1": adv_after[1],
            "strategy_buffer": strategy_after,
            "nodes_visited_p0": p0["total_nodes_visited"],
            "terminal_nodes_p0": p0["total_terminal_nodes"],
            "chance_nodes_p0": p0["total_chance_nodes"],
            "player_nodes_p0": p0["total_player_nodes"],
            "nodes_visited_p1": p1["total_nodes_visited"],
            "terminal_nodes_p1": p1["total_terminal_nodes"],
            "chance_nodes_p1": p1["total_chance_nodes"],
            "player_nodes_p1": p1["total_player_nodes"],
            "nodes_visited_iter": iteration_nodes["total_nodes_visited"],
            "terminal_nodes_iter": iteration_nodes["total_terminal_nodes"],
            "chance_nodes_iter": iteration_nodes["total_chance_nodes"],
            "player_nodes_iter": iteration_nodes["total_player_nodes"],
            "nodes_visited_cumulative": cumulative["total_nodes_visited"],
            "terminal_nodes_cumulative": cumulative["total_terminal_nodes"],
            "chance_nodes_cumulative": cumulative["total_chance_nodes"],
            "player_nodes_cumulative": cumulative["total_player_nodes"],
        }

    @torch.inference_mode()
    def unweighted_advantage_mse(
        self,
        player: int,
        sample_size: int = 8192,
    ) -> Optional[float]:
        memory = self._advantage_memories[player]
        if memory is None or len(memory) == 0:
            return None

        n = min(sample_size, len(memory))
        samples = memory.sample(n)

        x = torch.tensor(
            samples.info_state,
            dtype=torch.float32,
            device=self._device,
        )
        y = torch.tensor(
            samples.advantage,
            dtype=torch.float32,
            device=self._device,
        )
        prediction = self._advantage_networks[player](x)

        return float(
            torch.mean((prediction - y) ** 2)
            .detach()
            .cpu()
            .item()
        )


# =============================================================================
# MODEL EXPORT / POLICY FITTING
# =============================================================================

def fit_average_policy_from_scratch(
    solver: TrainingSolver,
) -> Optional[float]:
    """Fit the average strategy without perturbing DeepCFR training RNG."""

    memory = solver._strategy_memories
    if memory is None or len(memory) < CFG.batch_size_strategy:
        return None

    with PreserveRNG():
        # Reinitialize weights from scratch as used by DeepCFR.
        solver._policy_network.reset()

        # The hyperparameter search intentionally selected a separate policy LR
        # of 1e-3. The base solver otherwise reuses advantage LR.
        solver._optimizer_policy = torch.optim.Adam(
            solver._policy_network.parameters(),
            lr=CFG.policy_learning_rate,
        )
        solver._policy_network_train_steps = CFG.policy_network_train_steps
        solver._policy_gradient_clip = CFG.policy_gradient_clip

        loss = solver._learn_strategy_network()

    return None if loss is None else float(loss)


def save_inference_policy(
    path: Path,
    solver: TrainingSolver,
    *,
    completed_iterations: int,
    active_training_seconds: float,
    policy_loss: Optional[float],
    label: str,
) -> None:
    """Save a self-describing checkpoint usable by LBR and future GUI agents."""

    ensure_dir(path.parent)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "deepcfr_average_policy",
        "label": label,
        "game_name": CFG.game_name,
        "policy_network_layers": list(CFG.policy_network_layers),
        "policy_network_state_dict": cpu_state_dict(solver._policy_network),
        "num_distinct_actions": int(solver._num_actions),
        "information_state_size": int(solver._embedding_size),
        "completed_cfr_iterations": int(completed_iterations),
        "deepcfr_iteration": int(solver._iteration),
        "active_training_hours": float(active_training_seconds / 3600.0),
        "strategy_reservoir_size": buf_len(solver._strategy_memories),
        "policy_train_steps": int(CFG.policy_network_train_steps),
        "policy_learning_rate": float(CFG.policy_learning_rate),
        "policy_batch_size": int(CFG.batch_size_strategy),
        "policy_gradient_clip": float(CFG.policy_gradient_clip),
        "policy_weighted_mse_loss": policy_loss,
        "action_semantics": (
            "Stochastic DeepCFR average strategy. Mask illegal actions, "
            "renormalize legal probabilities, and SAMPLE an action."
        ),
        "created_at": datetime.now().astimezone().isoformat(),
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_network_only_checkpoint(
    path: Path,
    solver: TrainingSolver,
    *,
    completed_iterations: int,
    active_training_seconds: float,
) -> None:
    """Cheap diagnostic checkpoint. Reservoirs are deliberately omitted."""

    ensure_dir(path.parent)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "network_only_not_resumable",
        "game_name": CFG.game_name,
        "completed_cfr_iterations": int(completed_iterations),
        "deepcfr_iteration": int(solver._iteration),
        "active_training_hours": float(active_training_seconds / 3600.0),
        "policy_network_layers": list(CFG.policy_network_layers),
        "advantage_network_layers": list(CFG.advantage_network_layers),
        "policy_network_state_dict": cpu_state_dict(solver._policy_network),
        "advantage_networks_state_dict": [
            cpu_state_dict(network)
            for network in solver._advantage_networks
        ],
        "node_counts": solver.node_counts,
        "note": (
            "Not sufficient for exact resume because DeepCFR reservoir buffers "
            "are not included. Use recovery/ checkpoints for resume."
        ),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# =============================================================================
# FULL RESUMABLE RECOVERY CHECKPOINTS
# =============================================================================

def buffer_serialized_bytes(buffer) -> int:
    if buffer is None:
        return 0
    n = len(buffer)
    total = 0
    for field in buffer.experience:
        total += int(field[:n].nbytes)
    return total


def save_reservoir_buffer(
    folder: Path,
    buffer,
    *,
    memory_type: str,
) -> None:
    ensure_dir(folder)

    if buffer is None:
        atomic_json(
            folder / "meta.json",
            {
                "is_none": True,
                "memory_type": memory_type,
            },
        )
        return

    size = int(len(buffer))
    capacity = int(buffer.capacity.item())
    add_calls = int(buffer.add_calls.item())
    fields = list(buffer.experience._fields)

    meta = {
        "is_none": False,
        "memory_type": memory_type,
        "capacity": capacity,
        "size": size,
        "add_calls": add_calls,
        "fields": fields,
    }
    atomic_json(folder / "meta.json", meta)

    for field_name, array in zip(fields, buffer.experience):
        # Save only initialized reservoir rows. When restoring we allocate the
        # full capacity and copy this prefix back.
        np.save(
            folder / f"{field_name}.npy",
            array[:size],
            allow_pickle=False,
        )


def restore_reservoir_buffer(
    folder: Path,
):
    meta_path = folder / "meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta["is_none"]:
        return None

    memory_type = meta["memory_type"]
    if memory_type == "advantage":
        memory_cls = deep_cfr.AdvantageMemory
    elif memory_type == "strategy":
        memory_cls = deep_cfr.StrategyMemory
    else:
        raise ValueError(f"Unknown recovery memory_type: {memory_type}")

    capacity = int(meta["capacity"])
    size = int(meta["size"])
    add_calls = int(meta["add_calls"])
    field_names = list(meta["fields"])

    full_arrays = []
    chunk_rows = 32768

    for field_name in field_names:
        src = np.load(
            folder / f"{field_name}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        full_shape = (capacity, *src.shape[1:])
        dst = np.empty(full_shape, dtype=src.dtype)

        for start in range(0, size, chunk_rows):
            end = min(size, start + chunk_rows)
            dst[start:end] = src[start:end]

        full_arrays.append(dst)

    experience = memory_cls(*full_arrays)
    buffer = deep_cfr.ReservoirBuffer(
        np.array(capacity),
        experience,
    )
    buffer.add_calls = np.array(add_calls)
    return buffer


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if (
        state.get("torch_cuda") is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def recovery_slots(run_dir: Path) -> list[Path]:
    root = run_dir / "recovery"
    return [
        root / f"slot_{i}"
        for i in range(CFG.recovery_keep_slots)
    ]


def latest_recovery_dir(run_dir: Path) -> Optional[Path]:
    pointer = run_dir / "recovery" / "LATEST"
    if not pointer.exists():
        return None

    name = pointer.read_text(encoding="utf-8").strip()
    candidate = run_dir / "recovery" / name

    if not (
        candidate.is_dir()
        and (candidate / "COMPLETE").exists()
        and (candidate / "state.pt").exists()
    ):
        raise RuntimeError(
            f"Recovery pointer is invalid: {candidate}"
        )
    return candidate


def choose_next_recovery_slot(run_dir: Path) -> Path:
    slots = recovery_slots(run_dir)
    current = latest_recovery_dir(run_dir)

    if current is None:
        return slots[0]

    for slot in slots:
        if slot.resolve() != current.resolve():
            return slot

    return slots[0]


def save_full_recovery(
    *,
    run_dir: Path,
    solver: TrainingSolver,
    completed_iterations: int,
    active_training_seconds: float,
    completed_lbr_hours: set[float],
    next_recovery_training_hour: float,
    wallclock_started_at: str,
) -> Optional[Path]:
    """Write the next rotating recovery slot, leaving previous slot valid."""

    target = choose_next_recovery_slot(run_dir)
    tmp = target.parent / f".{target.name}.tmp"

    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)

    # `target` is deliberately the NON-current rotating slot. Removing that
    # older copy first keeps peak disk use near two full slots rather than
    # temporarily requiring three. The current LATEST slot remains untouched
    # and valid throughout the new save.
    current = latest_recovery_dir(run_dir)
    if target.exists():
        if current is not None and target.resolve() == current.resolve():
            raise RuntimeError(
                "Internal recovery rotation error: refusing to overwrite "
                "the current LATEST slot."
            )
        shutil.rmtree(target)

    ensure_dir(tmp)

    expected_bytes = (
        buffer_serialized_bytes(solver._advantage_memories[0])
        + buffer_serialized_bytes(solver._advantage_memories[1])
        + buffer_serialized_bytes(solver._strategy_memories)
    )

    # Keep a margin for metadata/state and filesystem bookkeeping.
    free_bytes = shutil.disk_usage(target.parent).free
    margin = 512 * 1024**2
    if free_bytes < expected_bytes + margin:
        shutil.rmtree(tmp, ignore_errors=True)
        print(
            "[RECOVERY-WARNING] skipped full recovery: "
            f"need about {(expected_bytes + margin)/(1024**3):.1f} GiB free, "
            f"have {free_bytes/(1024**3):.1f} GiB.",
            flush=True,
        )
        return None

    print(
        "[RECOVERY] saving full resumable state "
        f"at {active_training_seconds/3600:.2f} training h "
        f"(~{expected_bytes/(1024**3):.2f} GiB reservoir data)...",
        flush=True,
    )
    t0 = time.monotonic()

    save_reservoir_buffer(
        tmp / "advantage_p0",
        solver._advantage_memories[0],
        memory_type="advantage",
    )
    save_reservoir_buffer(
        tmp / "advantage_p1",
        solver._advantage_memories[1],
        memory_type="advantage",
    )
    save_reservoir_buffer(
        tmp / "strategy",
        solver._strategy_memories,
        memory_type="strategy",
    )

    state = {
        "schema_version": SCHEMA_VERSION,
        "game_name": CFG.game_name,
        "config": asdict(CFG),
        "completed_iterations": int(completed_iterations),
        "deepcfr_iteration": int(solver._iteration),
        "active_training_seconds": float(active_training_seconds),
        "completed_lbr_hours": sorted(float(x) for x in completed_lbr_hours),
        "next_recovery_training_hour": float(next_recovery_training_hour),
        "wallclock_started_at": wallclock_started_at,
        "node_counts": solver.node_counts,
        "advantage_networks_state_dict": [
            cpu_state_dict(network)
            for network in solver._advantage_networks
        ],
        "policy_network_state_dict": cpu_state_dict(solver._policy_network),
        "optimizer_advantages_state_dict": [
            optimizer.state_dict()
            for optimizer in solver._optimizer_advantages
        ],
        "optimizer_policy_state_dict": (
            solver._optimizer_policy.state_dict()
            if solver._optimizer_policy is not None
            else None
        ),
        "rng_state": capture_rng_state(),
        "saved_at": datetime.now().astimezone().isoformat(),
    }

    torch.save(state, tmp / "state.pt")
    (tmp / "COMPLETE").write_text("ok\n", encoding="utf-8")

    # The current LATEST alternate slot stayed valid while this temp slot was
    # being written. Promotion is now a simple directory rename.
    tmp.rename(target)

    pointer_tmp = target.parent / "LATEST.tmp"
    pointer_tmp.write_text(target.name + "\n", encoding="utf-8")
    pointer_tmp.replace(target.parent / "LATEST")

    elapsed = time.monotonic() - t0
    print(
        f"[RECOVERY] complete: {target} ({elapsed/60:.1f} min)",
        flush=True,
    )
    return target


def restore_full_recovery(
    *,
    run_dir: Path,
    solver: TrainingSolver,
) -> dict:
    recovery = latest_recovery_dir(run_dir)
    if recovery is None:
        raise FileNotFoundError(
            f"No valid full recovery checkpoint in {run_dir / 'recovery'}"
        )

    print(f"[RESUME] loading {recovery}", flush=True)
    state = torch_load_full(
        recovery / "state.pt",
        map_location="cpu",
    )

    if int(state.get("schema_version", -1)) != SCHEMA_VERSION:
        raise RuntimeError(
            "Recovery schema mismatch. "
            f"Found {state.get('schema_version')}, expected {SCHEMA_VERSION}."
        )
    if state.get("game_name") != CFG.game_name:
        raise RuntimeError(
            "Recovery game does not match this script."
        )

    for p in range(solver._num_players):
        solver._advantage_networks[p].load_state_dict(
            state["advantage_networks_state_dict"][p]
        )
        solver._advantage_networks[p].to(solver._device)

    solver._policy_network.load_state_dict(
        state["policy_network_state_dict"]
    )
    solver._policy_network.to(solver._device)

    print("[RESUME] restoring advantage reservoir P0...", flush=True)
    solver._advantage_memories[0] = restore_reservoir_buffer(
        recovery / "advantage_p0"
    )
    print("[RESUME] restoring advantage reservoir P1...", flush=True)
    solver._advantage_memories[1] = restore_reservoir_buffer(
        recovery / "advantage_p1"
    )
    print("[RESUME] restoring strategy reservoir...", flush=True)
    solver._strategy_memories = restore_reservoir_buffer(
        recovery / "strategy"
    )

    solver._iteration = int(state["deepcfr_iteration"])
    solver._node_counts = {
        key: int(state["node_counts"][key])
        for key in NODE_COUNTER_KEYS
    }

    # Optimizer state is not strictly required because advantage networks are
    # reinitialized before their next training step, but restore it for a
    # complete checkpoint.
    for p in range(solver._num_players):
        solver._optimizer_advantages[p].load_state_dict(
            state["optimizer_advantages_state_dict"][p]
        )
        move_optimizer_state_to_device(
            solver._optimizer_advantages[p],
            solver._device,
        )

    if (
        state.get("optimizer_policy_state_dict") is not None
        and solver._optimizer_policy is not None
    ):
        solver._optimizer_policy.load_state_dict(
            state["optimizer_policy_state_dict"]
        )
        move_optimizer_state_to_device(
            solver._optimizer_policy,
            solver._device,
        )

    restore_rng_state(state["rng_state"])

    print(
        "[RESUME] restored: "
        f"iterations={state['completed_iterations']}, "
        f"training={state['active_training_seconds']/3600:.3f} h, "
        f"buffers=("
        f"{buf_len(solver._advantage_memories[0]):,}, "
        f"{buf_len(solver._advantage_memories[1]):,}, "
        f"{buf_len(solver._strategy_memories):,})",
        flush=True,
    )
    return state


# =============================================================================
# CSV ROLLBACK WHEN RESUMING FROM AN OLDER FULL CHECKPOINT
# =============================================================================

def rewrite_csv_filtered(
    path: Path,
    fieldnames: list[str],
    keep_fn,
) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return

    kept = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if keep_fn(row):
                    kept.append(row)
            except Exception:
                # Malformed partial tail row from a crash is discarded.
                pass

    tmp = path.with_suffix(path.suffix + ".resume_tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in kept:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    tmp.replace(path)


def rollback_logs_to_recovery(
    *,
    train_csv: Path,
    lbr_csv: Path,
    completed_iterations: int,
    completed_lbr_hours: set[float],
) -> None:
    rewrite_csv_filtered(
        train_csv,
        TRAIN_FIELDS,
        lambda row: int(float(row["iteration"])) <= completed_iterations,
    )

    allowed = {round(float(x), 6) for x in completed_lbr_hours}
    rewrite_csv_filtered(
        lbr_csv,
        LBR_FIELDS,
        lambda row: (
            row.get("kind") == "final"
            and False
        ) or (
            row.get("kind") == "periodic"
            and round(float(row["scheduled_training_hour"]), 6) in allowed
        ),
    )


# =============================================================================
# LBR EVALUATION
# =============================================================================

LBR_FIELDS = [
    "kind",
    "label",
    "scheduled_training_hour",
    "active_training_hours",
    "wallclock_hours",
    "iteration",
    "policy_loss",
    "strategy_buffer",
    "hands_per_seat",
    "rollouts",
    "start_round",
    "seed",
    "improvement_p0",
    "improvement_p0_ci_low",
    "improvement_p0_ci_high",
    "improvement_p1",
    "improvement_p1_ci_low",
    "improvement_p1_ci_high",
    "lbr_nashconv_lb",
    "lbr_exploitability_lb",
    "lbr_exploitability_ci_low",
    "lbr_exploitability_ci_high",
    "result_json",
]


def run_lbr(
    *,
    run_dir: Path,
    snapshot: Path,
    kind: str,
    label: str,
    scheduled_training_hour: float,
    active_training_seconds: float,
    wallclock_seconds: float,
    iteration: int,
    policy_loss: Optional[float],
    strategy_buffer: int,
    hands: int,
    start_round: int,
    seed: int,
    bootstrap: int,
) -> Optional[dict]:
    evaluate_lbr = Path(__file__).resolve().parent / "evaluate_lbr.py"
    if not evaluate_lbr.exists():
        print(
            f"[LBR-WARNING] {evaluate_lbr} not found; skipping {label}",
            flush=True,
        )
        return None

    out_dir = run_dir / "lbr" / label
    log_path = run_dir / "logs" / f"{label}.log"
    ensure_dir(out_dir)
    ensure_dir(log_path.parent)

    cmd = [
        sys.executable,
        str(evaluate_lbr),
        "--checkpoint",
        str(snapshot.resolve()),
        "--hands-per-seat",
        str(hands),
        "--rollouts",
        str(CFG.lbr_rollouts),
        "--exact-cap",
        str(CFG.lbr_exact_cap),
        "--start-round",
        str(start_round),
        "--workers",
        str(CFG.lbr_workers),
        "--device",
        "cpu",
        "--seed",
        str(seed),
        "--bootstrap",
        str(bootstrap),
        "--output-dir",
        str(out_dir.resolve()),
    ]

    print(
        f"[LBR] {label}: iter={iteration}, "
        f"train={active_training_seconds/3600:.2f} h, "
        f"hands/seat={hands}, start_round={start_round}",
        flush=True,
    )

    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    eval_seconds = time.monotonic() - t0

    if process.returncode != 0:
        print(
            f"[LBR-WARNING] failed; see {log_path}",
            flush=True,
        )
        return None

    result_path = out_dir / "lbr_results.json"
    if not result_path.exists():
        print(
            f"[LBR-WARNING] no result JSON at {result_path}",
            flush=True,
        )
        return None

    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)

    p0 = result["improvement_p0"]
    p1 = result["improvement_p1"]
    lb = result["lower_bound"]

    row = {
        "kind": kind,
        "label": label,
        "scheduled_training_hour": scheduled_training_hour,
        "active_training_hours": active_training_seconds / 3600.0,
        "wallclock_hours": wallclock_seconds / 3600.0,
        "iteration": iteration,
        "policy_loss": policy_loss,
        "strategy_buffer": int(strategy_buffer),
        "hands_per_seat": hands,
        "rollouts": CFG.lbr_rollouts,
        "start_round": start_round,
        "seed": seed,
        "improvement_p0": p0["mean"],
        "improvement_p0_ci_low": p0["ci95_low"],
        "improvement_p0_ci_high": p0["ci95_high"],
        "improvement_p1": p1["mean"],
        "improvement_p1_ci_low": p1["ci95_low"],
        "improvement_p1_ci_high": p1["ci95_high"],
        "lbr_nashconv_lb": lb["lbr_nashconv_lower_bound"],
        "lbr_exploitability_lb": lb["lbr_exploitability_lower_bound"],
        "lbr_exploitability_ci_low": lb["exploitability_ci95_low"],
        "lbr_exploitability_ci_high": lb["exploitability_ci95_high"],
        "result_json": str(result_path),
    }

    print(
        f"[LBR] {label}: exploitability-LB="
        f"{row['lbr_exploitability_lb']:+.6f} "
        f"CI=[{row['lbr_exploitability_ci_low']:+.6f}, "
        f"{row['lbr_exploitability_ci_high']:+.6f}] "
        f"({eval_seconds/60:.1f} min)",
        flush=True,
    )

    return row


# =============================================================================
# VALIDATION / METRICS
# =============================================================================

def validate_environment(game) -> None:
    errors = []

    if game.max_game_length() != 19:
        errors.append(
            f"max_game_length={game.max_game_length()} expected 19"
        )
    if list(game.information_state_tensor_shape()) != [291]:
        errors.append(
            f"info shape={game.information_state_tensor_shape()} expected [291]"
        )
    if list(game.observation_tensor_shape()) != [231]:
        errors.append(
            f"obs shape={game.observation_tensor_shape()} expected [231]"
        )
    if game.num_distinct_actions() != 3:
        errors.append(
            f"num_distinct_actions={game.num_distinct_actions()} expected 3"
        )
    if (
        abs(game.min_utility() + 39.0) > 1e-9
        or abs(game.max_utility() - 39.0) > 1e-9
    ):
        errors.append(
            f"utility=[{game.min_utility()}, {game.max_utility()}] "
            "expected [-39, 39]"
        )
    if not hasattr(pyspiel, "five_card_stud_lbr"):
        errors.append("pyspiel.five_card_stud_lbr is missing")

    # Check the custom DeepCFR fork contains the helpers this trainer relies on.
    for name in (
        "ReservoirBuffer",
        "AdvantageMemory",
        "StrategyMemory",
        "_slice_buffer_experience",
    ):
        if not hasattr(deep_cfr, name):
            errors.append(
                f"custom deep_cfr.py is missing required symbol: {name}"
            )

    if errors:
        raise RuntimeError(
            "Environment validation failed:\n - "
            + "\n - ".join(errors)
        )


TRAIN_FIELDS = [
    "iteration",
    "deepcfr_iteration",
    "active_training_hours",
    "wallclock_hours",
    "iteration_seconds",
    "collect_p0_s",
    "collect_p1_s",
    "adv_train_p0_s",
    "adv_train_p1_s",
    "adv_loss_p0",
    "adv_loss_p1",
    "normalized_adv_loss_p0",
    "normalized_adv_loss_p1",
    "adv_added_p0",
    "adv_added_p1",
    "strategy_added",
    "adv_buffer_p0",
    "adv_buffer_p1",
    "strategy_buffer",
    "nodes_visited_p0",
    "terminal_nodes_p0",
    "chance_nodes_p0",
    "player_nodes_p0",
    "nodes_visited_p1",
    "terminal_nodes_p1",
    "chance_nodes_p1",
    "player_nodes_p1",
    "nodes_visited_iter",
    "terminal_nodes_iter",
    "chance_nodes_iter",
    "player_nodes_iter",
    "nodes_visited_cumulative",
    "terminal_nodes_cumulative",
    "chance_nodes_cumulative",
    "player_nodes_cumulative",
    "nodes_per_collection_second",
    "rss_mb",
    "gpu_alloc_mb",
    "gpu_reserved_mb",
    "gpu_peak_mb",
]


def normalized_weighted_loss(
    weighted_loss: Optional[float],
    deepcfr_iteration: int,
) -> Optional[float]:
    if weighted_loss is None:
        return None
    # Samples in one reservoir come from many t values, so weighted_loss/t is
    # only a diagnostic scaling correction, not an exact unweighted MSE.
    return float(weighted_loss) / max(1, int(deepcfr_iteration))


def ensure_csv_headers(train_csv: Path, lbr_csv: Path) -> None:
    if not train_csv.exists():
        with open(train_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TRAIN_FIELDS).writeheader()
    if not lbr_csv.exists():
        with open(lbr_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LBR_FIELDS).writeheader()


# =============================================================================
# SOLVER CREATION
# =============================================================================

def make_solver(game) -> TrainingSolver:
    return TrainingSolver(
        game=game,
        policy_network_layers=CFG.policy_network_layers,
        advantage_network_layers=CFG.advantage_network_layers,
        num_iterations=1,
        num_traversals=CFG.num_traversals,
        learning_rate=CFG.advantage_learning_rate,
        batch_size_advantage=CFG.batch_size_advantage,
        batch_size_strategy=CFG.batch_size_strategy,
        memory_capacity=CFG.memory_capacity,
        policy_network_train_steps=CFG.policy_network_train_steps,
        advantage_network_train_steps=CFG.advantage_network_train_steps,
        reinitialize_advantage_networks=CFG.reinitialize_advantage_networks,
        device=CFG.device,
        seed=CFG.seed,
        print_nash_convs=False,
        traversal_workers=CFG.traversal_workers,
        mp_context=CFG.mp_context,
        game_name=CFG.game_name,
        game_params={},
        advantage_gradient_clip=CFG.advantage_gradient_clip,
        policy_gradient_clip=CFG.policy_gradient_clip,
    )


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "72-hour DeepCFR training for custom 24-card Five-Card Stud."
        )
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Traversal worker count for a NEW run (default: 8).",
    )
    parser.add_argument(
        "--lbr-workers",
        type=int,
        default=None,
        help="LBR worker count (default: 8).",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help=(
            "Target ACTIVE DeepCFR training hours. "
            "Default 72. Can be set to 168 when extending a resumed run."
        ),
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Existing run directory to resume from its latest full recovery.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Output prefix for a NEW run.",
    )
    parser.add_argument(
        "--skip-periodic-lbr",
        action="store_true",
        help="Train without intermediate LBR evaluations.",
    )
    parser.add_argument(
        "--skip-final-lbr",
        action="store_true",
        help="Export final model but do not run final LBR.",
    )
    parser.add_argument(
        "--final-lbr-hands",
        type=int,
        default=None,
        help="Override final LBR hands per seat.",
    )
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    args = parse_args()

    # For a resumed run, the algorithmic settings must come from the original
    # run config. Only target duration may be extended.
    resume_run_dir = (
        Path(args.resume).expanduser().resolve()
        if args.resume
        else None
    )

    if resume_run_dir is not None:
        config_path = resume_run_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Missing original config: {config_path}"
            )
        with open(config_path, "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)

        # Restore all Config fields that existed in the saved run.
        for field_name in CFG.__dataclass_fields__:
            if field_name in saved_cfg:
                value = saved_cfg[field_name]
                # JSON converts tuples to lists.
                current = getattr(CFG, field_name)
                if isinstance(current, tuple):
                    value = tuple(value)
                setattr(CFG, field_name, value)

        if args.workers is not None and int(args.workers) != CFG.traversal_workers:
            raise ValueError(
                "Do not change traversal workers while resuming. "
                f"Original={CFG.traversal_workers}, requested={args.workers}."
            )
        if args.lbr_workers is not None:
            CFG.lbr_workers = int(args.lbr_workers)
        if args.hours is not None:
            if args.hours <= 0:
                raise ValueError("--hours must be > 0")
            CFG.target_training_hours = float(args.hours)
    else:
        if args.workers is not None:
            if args.workers < 1:
                raise ValueError("--workers must be >= 1")
            CFG.traversal_workers = int(args.workers)
        if args.lbr_workers is not None:
            if args.lbr_workers < 1:
                raise ValueError("--lbr-workers must be >= 1")
            CFG.lbr_workers = int(args.lbr_workers)
        if args.hours is not None:
            if args.hours <= 0:
                raise ValueError("--hours must be > 0")
            CFG.target_training_hours = float(args.hours)
        if args.run_name:
            CFG.run_name = str(args.run_name)

    if args.final_lbr_hands is not None:
        if args.final_lbr_hands <= 0:
            raise ValueError("--final-lbr-hands must be > 0")
        CFG.lbr_hands_final = int(args.final_lbr_hands)

    set_seed(CFG.seed)

    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if CFG.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    game = pyspiel.load_game(CFG.game_name)
    validate_environment(game)

    if resume_run_dir is None:
        run_dir = (
            Path("runs")
            / f"{CFG.run_name}_{now_str()}"
        ).resolve()
        ensure_dir(run_dir)
        atomic_json(run_dir / "config.json", asdict(CFG))
        wallclock_started_at = datetime.now().astimezone().isoformat()
    else:
        run_dir = resume_run_dir
        wallclock_started_at = None

    export_dir = run_dir / "exports"
    snapshot_dir = run_dir / "policy_snapshots"
    network_ckpt_dir = run_dir / "network_checkpoints"
    log_dir = run_dir / "logs"
    for directory in (
        export_dir,
        snapshot_dir,
        network_ckpt_dir,
        log_dir,
        run_dir / "lbr",
        run_dir / "recovery",
    ):
        ensure_dir(directory)

    train_csv = run_dir / "train_metrics.csv"
    lbr_csv = run_dir / "lbr_curve.csv"
    ensure_csv_headers(train_csv, lbr_csv)

    solver = make_solver(game)

    completed_iterations = 0
    active_training_seconds = 0.0
    completed_lbr_hours: set[float] = set()
    next_recovery_training_hour = CFG.recovery_every_training_hours

    if resume_run_dir is not None:
        state = restore_full_recovery(
            run_dir=run_dir,
            solver=solver,
        )
        completed_iterations = int(state["completed_iterations"])
        active_training_seconds = float(state["active_training_seconds"])
        completed_lbr_hours = {
            float(x) for x in state.get("completed_lbr_hours", [])
        }
        next_recovery_training_hour = float(
            state.get(
                "next_recovery_training_hour",
                (
                    math.floor(
                        active_training_seconds
                        / 3600.0
                        / CFG.recovery_every_training_hours
                    )
                    + 1
                )
                * CFG.recovery_every_training_hours,
            )
        )
        wallclock_started_at = state.get(
            "wallclock_started_at",
            datetime.now().astimezone().isoformat(),
        )

        rollback_logs_to_recovery(
            train_csv=train_csv,
            lbr_csv=lbr_csv,
            completed_iterations=completed_iterations,
            completed_lbr_hours=completed_lbr_hours,
        )
    else:
        # Initial full recovery with empty reservoirs is tiny and guarantees
        # there is always a valid resume point.
        save_full_recovery(
            run_dir=run_dir,
            solver=solver,
            completed_iterations=0,
            active_training_seconds=0.0,
            completed_lbr_hours=set(),
            next_recovery_training_hour=next_recovery_training_hour,
            wallclock_started_at=wallclock_started_at,
        )

    # Update config on resume only for target duration / evaluator overrides.
    atomic_json(run_dir / "config.json", asdict(CFG))

    atomic_json(
        run_dir / "system_info.json",
        {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.executable,
            "python_version": platform.python_version(),
            "pyspiel": pyspiel.__file__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "logical_cpus": os.cpu_count(),
            "ram_gb": (
                psutil.virtual_memory().total / (1024 ** 3)
                if HAVE_PSUTIL
                else None
            ),
            "game": str(game),
            "max_game_length": game.max_game_length(),
            "info_shape": list(game.information_state_tensor_shape()),
            "obs_shape": list(game.observation_tensor_shape()),
            "utility": [game.min_utility(), game.max_utility()],
            "training_configuration": {
                "advantage_layers": list(CFG.advantage_network_layers),
                "num_traversals": CFG.num_traversals,
                "advantage_steps": CFG.advantage_network_train_steps,
                "advantage_lr": CFG.advantage_learning_rate,
                "batch": CFG.batch_size_advantage,
                "gradient_clip": CFG.advantage_gradient_clip,
            },
        },
    )

    print("=" * 112)
    print("3-DAY / 72-HOUR DEEPCFR TRAINING — 12H-STYLE PARAMETERS")
    print("=" * 112)
    print("Run dir:", run_dir)
    print("Resume:", resume_run_dir is not None)
    print(
        "Active training:",
        f"{active_training_seconds/3600:.3f} / "
        f"{CFG.target_training_hours:.3f} h",
    )
    print("Device:", CFG.device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Traversal workers:", CFG.traversal_workers)
    print("Traversals/player/iteration:", CFG.num_traversals)
    print("Advantage network:", CFG.advantage_network_layers)
    print("Advantage steps:", CFG.advantage_network_train_steps)
    print("Advantage LR:", CFG.advantage_learning_rate)
    print("Advantage batch:", CFG.batch_size_advantage)
    print("Advantage grad clip:", CFG.advantage_gradient_clip)
    print("Policy network:", CFG.policy_network_layers)
    print("Policy steps:", CFG.policy_network_train_steps)
    print("Policy LR:", CFG.policy_learning_rate)
    print("Memory capacity:", f"{CFG.memory_capacity:,}")
    print(
        "Full recovery every:",
        f"{CFG.recovery_every_training_hours:g} active training h",
    )
    print(
        "IMPORTANT: 72 h means ACTIVE DeepCFR training. "
        "LBR/checkpoint time is extra."
    )
    print(
        "LBR: t=0 untrained baseline; then 2,4,6,8,10,12,24,36,48,60 h; "
        "strong final evaluation at 72 h."
    )
    print("=" * 112, flush=True)

    session_wallclock_start = time.monotonic()
    last_heartbeat = session_wallclock_start
    iteration_times: list[float] = []
    total_collection_seconds_session = 0.0

    peak_process_rss_mb = max(0.0, rss_mb())
    peak_gpu_alloc_mb = 0.0
    peak_gpu_reserved_mb = 0.0

    stop_reason = "training_budget_completed"
    in_iteration = False
    exception_to_raise = None

    # Graceful SIGTERM where the OS/runtime provides it.
    def _sigterm_handler(signum, frame):
        del signum, frame
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sigterm_handler)

    # ---------------------------------------------------------------------
    # t=0 baseline: exactly the same interpretation as the old 12 h plot.
    # This is the randomly initialized/untrained neural average-policy model,
    # NOT a uniform strategy and NOT a trained DeepCFR checkpoint.
    # ---------------------------------------------------------------------
    if (
        not args.skip_periodic_lbr
        and 0.0 not in completed_lbr_hours
        and active_training_seconds <= 1e-9
        and completed_iterations == 0
    ):
        baseline_path = snapshot_dir / "policy_t000p0h_untrained.pt"
        save_inference_policy(
            baseline_path,
            solver,
            completed_iterations=0,
            active_training_seconds=0.0,
            policy_loss=None,
            label="t0_untrained",
        )
        baseline_row = run_lbr(
            run_dir=run_dir,
            snapshot=baseline_path,
            kind="baseline",
            label="t0_untrained",
            scheduled_training_hour=0.0,
            active_training_seconds=0.0,
            wallclock_seconds=(time.monotonic() - session_wallclock_start),
            iteration=0,
            policy_loss=None,
            strategy_buffer=0,
            hands=CFG.lbr_hands_periodic,
            start_round=0,
            seed=CFG.lbr_seed,
            bootstrap=CFG.lbr_bootstrap_periodic,
        )
        if baseline_row is not None:
            append_csv(lbr_csv, LBR_FIELDS, baseline_row)
            completed_lbr_hours.add(0.0)

    pending_lbr_hours = [
        float(hour)
        for hour in CFG.lbr_milestones_training_hours
        if float(hour) not in completed_lbr_hours
        and float(hour) < CFG.target_training_hours
        and float(hour) > active_training_seconds / 3600.0
    ]

    try:
        while active_training_seconds < CFG.target_training_hours * 3600.0:
            remaining_training_seconds = (
                CFG.target_training_hours * 3600.0
                - active_training_seconds
            )

            if iteration_times:
                predicted = statistics.median(
                    iteration_times[-CFG.recent_iteration_window:]
                )
                # Finish close to, but not grossly beyond, the requested active
                # training budget.
                if remaining_training_seconds < 0.50 * predicted:
                    print(
                        "[STOP] remaining active training budget "
                        f"{remaining_training_seconds/60:.1f} min is less than "
                        f"half the predicted next iteration "
                        f"({predicted/60:.1f} min).",
                        flush=True,
                    )
                    break

            in_iteration = True
            t0 = time.perf_counter()
            stats = solver.train_one_complete_iteration()
            iteration_seconds = time.perf_counter() - t0
            in_iteration = False

            completed_iterations += 1
            active_training_seconds += iteration_seconds
            iteration_times.append(iteration_seconds)

            collection_seconds = (
                stats["collect_p0_s"] + stats["collect_p1_s"]
            )
            total_collection_seconds_session += collection_seconds

            current_gpu = gpu_stats()
            current_rss = rss_mb()
            if current_rss >= 0:
                peak_process_rss_mb = max(
                    peak_process_rss_mb, current_rss
                )
            peak_gpu_alloc_mb = max(
                peak_gpu_alloc_mb,
                current_gpu["gpu_alloc_mb"],
            )
            peak_gpu_reserved_mb = max(
                peak_gpu_reserved_mb,
                current_gpu["gpu_reserved_mb"],
            )

            deep_iter = int(solver._iteration)
            wallclock_seconds = (
                time.monotonic() - session_wallclock_start
            )

            train_row = {
                "iteration": completed_iterations,
                "deepcfr_iteration": deep_iter,
                "active_training_hours": active_training_seconds / 3600.0,
                "wallclock_hours": wallclock_seconds / 3600.0,
                "iteration_seconds": iteration_seconds,
                **stats,
                "normalized_adv_loss_p0": normalized_weighted_loss(
                    stats["adv_loss_p0"], deep_iter
                ),
                "normalized_adv_loss_p1": normalized_weighted_loss(
                    stats["adv_loss_p1"], deep_iter
                ),
                "nodes_per_collection_second": (
                    stats["nodes_visited_iter"] / collection_seconds
                    if collection_seconds > 0
                    else 0.0
                ),
                "rss_mb": current_rss,
                **current_gpu,
            }
            append_csv(
                train_csv,
                TRAIN_FIELDS,
                train_row,
            )

            if (
                CFG.network_checkpoint_every_iterations > 0
                and completed_iterations
                % CFG.network_checkpoint_every_iterations
                == 0
            ):
                save_network_only_checkpoint(
                    network_ckpt_dir / "latest.pt",
                    solver,
                    completed_iterations=completed_iterations,
                    active_training_seconds=active_training_seconds,
                )

            # Full recovery is based on ACTIVE training time. If a long
            # iteration crosses more than one boundary, save once and advance
            # to the next future boundary.
            if (
                active_training_seconds / 3600.0
                >= next_recovery_training_hour
            ):
                while (
                    next_recovery_training_hour
                    <= active_training_seconds / 3600.0
                ):
                    next_recovery_training_hour += (
                        CFG.recovery_every_training_hours
                    )

                save_full_recovery(
                    run_dir=run_dir,
                    solver=solver,
                    completed_iterations=completed_iterations,
                    active_training_seconds=active_training_seconds,
                    completed_lbr_hours=completed_lbr_hours,
                    next_recovery_training_hour=next_recovery_training_hour,
                    wallclock_started_at=wallclock_started_at,
                )

            # Periodic LBR is deliberately outside active training time.
            while (
                pending_lbr_hours
                and active_training_seconds / 3600.0
                >= pending_lbr_hours[0]
            ):
                scheduled_hour = pending_lbr_hours.pop(0)

                if args.skip_periodic_lbr:
                    completed_lbr_hours.add(scheduled_hour)
                    continue

                print(
                    f"[POLICY] fitting average policy for "
                    f"{scheduled_hour:g} h milestone...",
                    flush=True,
                )
                policy_loss = fit_average_policy_from_scratch(solver)

                if policy_loss is None:
                    print(
                        "[LBR-SKIP] strategy reservoir is still too small.",
                        flush=True,
                    )
                    completed_lbr_hours.add(scheduled_hour)
                    continue

                label = (
                    f"t{scheduled_hour:05.1f}h"
                    f"_iter_{completed_iterations:06d}"
                ).replace(".", "p")
                snapshot = (
                    snapshot_dir / f"policy_{label}.pt"
                )

                save_inference_policy(
                    snapshot,
                    solver,
                    completed_iterations=completed_iterations,
                    active_training_seconds=active_training_seconds,
                    policy_loss=policy_loss,
                    label=label,
                )

                # Convenience pointer for testing the most recent exported
                # policy while training is still running.
                shutil.copy2(
                    snapshot,
                    export_dir / "latest_policy.pt",
                )

                lbr_row = run_lbr(
                    run_dir=run_dir,
                    snapshot=snapshot,
                    kind="periodic",
                    label=label,
                    scheduled_training_hour=scheduled_hour,
                    active_training_seconds=active_training_seconds,
                    wallclock_seconds=(
                        time.monotonic() - session_wallclock_start
                    ),
                    iteration=completed_iterations,
                    policy_loss=policy_loss,
                    strategy_buffer=buf_len(solver._strategy_memories),
                    hands=CFG.lbr_hands_periodic,
                    start_round=0,
                    seed=CFG.lbr_seed,
                    bootstrap=CFG.lbr_bootstrap_periodic,
                )
                if lbr_row is not None:
                    append_csv(
                        lbr_csv,
                        LBR_FIELDS,
                        lbr_row,
                    )

                completed_lbr_hours.add(scheduled_hour)

                # Persist milestone bookkeeping immediately so a later crash
                # does not cause needless duplicate evaluation after the next
                # recovery save.
                atomic_json(
                    run_dir / "progress.json",
                    {
                        "completed_iterations": completed_iterations,
                        "active_training_hours": active_training_seconds / 3600.0,
                        "completed_lbr_hours": sorted(completed_lbr_hours),
                        "latest_policy": str(
                            export_dir / "latest_policy.pt"
                        ),
                    },
                )

            if (
                time.monotonic() - last_heartbeat
                >= CFG.heartbeat_seconds
            ):
                last_heartbeat = time.monotonic()
                print(
                    f"[TRAIN] iter={completed_iterations:5d} "
                    f"train={active_training_seconds/3600:6.2f}/"
                    f"{CFG.target_training_hours:.0f}h "
                    f"iter_time={iteration_seconds:6.1f}s "
                    f"loss=({stats['adv_loss_p0']:.3g}, "
                    f"{stats['adv_loss_p1']:.3g}) "
                    f"buffers=("
                    f"{stats['adv_buffer_p0']:,}, "
                    f"{stats['adv_buffer_p1']:,}, "
                    f"{stats['strategy_buffer']:,}) "
                    f"nodes_total="
                    f"{stats['nodes_visited_cumulative']:,} "
                    f"RSS={current_rss:.0f}MB "
                    f"GPU={current_gpu['gpu_alloc_mb']:.0f}MB",
                    flush=True,
                )

    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        print("\n[STOP] KeyboardInterrupt", flush=True)
    except Exception as exc:
        stop_reason = "exception"
        exception_to_raise = exc
        traceback.print_exc()

    # -------------------------------------------------------------------------
    # FINALIZATION
    # -------------------------------------------------------------------------

    wallclock_before_finalization = (
        time.monotonic() - session_wallclock_start
    )

    if in_iteration:
        print(
            "[RECOVERY] interruption occurred inside a CFR iteration. "
            "Current partial iteration will NOT be written as a resumable "
            "checkpoint; the previous COMPLETE recovery slot remains valid.",
            flush=True,
        )
    else:
        # Always create a fresh full state after a clean iteration boundary.
        save_full_recovery(
            run_dir=run_dir,
            solver=solver,
            completed_iterations=completed_iterations,
            active_training_seconds=active_training_seconds,
            completed_lbr_hours=completed_lbr_hours,
            next_recovery_training_hour=next_recovery_training_hour,
            wallclock_started_at=wallclock_started_at,
        )

    final_policy_loss = None
    final_policy_path = None
    final_lbr_rows = []

    # Even on Ctrl+C, export a usable policy from data collected so far. On an
    # exception we still try, but failures here do not mask the original error.
    try:
        print("\n[FINAL] fitting average policy from strategy reservoir...", flush=True)
        final_policy_loss = fit_average_policy_from_scratch(solver)

        if final_policy_loss is not None:
            final_policy_path = export_dir / "final_policy.pt"
            save_inference_policy(
                final_policy_path,
                solver,
                completed_iterations=completed_iterations,
                active_training_seconds=active_training_seconds,
                policy_loss=final_policy_loss,
                label="final",
            )
            shutil.copy2(
                final_policy_path,
                export_dir / "latest_policy.pt",
            )

            atomic_json(
                export_dir / "model_manifest.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "model": str(final_policy_path),
                    "game_name": CFG.game_name,
                    "policy_type": "DeepCFR stochastic average strategy",
                    "policy_network_layers": list(CFG.policy_network_layers),
                    "information_state_shape": [291],
                    "num_actions": 3,
                    "action_ids": {
                        "0": "Fold",
                        "1": "Call/Check",
                        "2": "Raise",
                    },
                    "completed_cfr_iterations": completed_iterations,
                    "active_training_hours": active_training_seconds / 3600.0,
                    "strategy_reservoir_size": buf_len(
                        solver._strategy_memories
                    ),
                    "future_usage": (
                        "Load policy_network_state_dict into deep_cfr.MLP with "
                        "Softmax final activation. At a player decision, query "
                        "information_state_tensor(), mask illegal actions, "
                        "renormalize, and sample from the legal probabilities."
                    ),
                },
            )

            # Final LBR is AFTER the model is already safely exported.
            if (
                not args.skip_final_lbr
                and stop_reason == "training_budget_completed"
            ):
                for start_round in CFG.final_lbr_start_rounds:
                    label = f"final_start_round_{start_round}"
                    row = run_lbr(
                        run_dir=run_dir,
                        snapshot=final_policy_path,
                        kind="final",
                        label=label,
                        scheduled_training_hour=CFG.target_training_hours,
                        active_training_seconds=active_training_seconds,
                        wallclock_seconds=(
                            time.monotonic() - session_wallclock_start
                        ),
                        iteration=completed_iterations,
                        policy_loss=final_policy_loss,
                        strategy_buffer=buf_len(solver._strategy_memories),
                        hands=CFG.lbr_hands_final,
                        start_round=start_round,
                        seed=CFG.lbr_seed,
                        bootstrap=CFG.lbr_bootstrap_final,
                    )
                    if row is not None:
                        append_csv(
                            lbr_csv,
                            LBR_FIELDS,
                            row,
                        )
                        final_lbr_rows.append(row)

    except Exception:
        print(
            "[FINAL-WARNING] final policy/LBR finalization failed:",
            flush=True,
        )
        traceback.print_exc()

    total_session_wallclock_seconds = (
        time.monotonic() - session_wallclock_start
    )
    node_counts = solver.node_counts
    counter_consistent = (
        node_counts["total_nodes_visited"]
        == node_counts["total_terminal_nodes"]
        + node_counts["total_chance_nodes"]
        + node_counts["total_player_nodes"]
    )

    summary = {
        "run_dir": str(run_dir),
        "schema_version": SCHEMA_VERSION,
        "wallclock_started_at_original": wallclock_started_at,
        "finished_at": datetime.now().astimezone().isoformat(),
        "stop_reason": stop_reason,
        "target_active_training_hours": CFG.target_training_hours,
        "active_training_hours": active_training_seconds / 3600.0,
        "completed_cfr_iterations": completed_iterations,
        "deepcfr_iteration": int(solver._iteration),
        "session_wallclock_hours": total_session_wallclock_seconds / 3600.0,
        "session_wallclock_before_finalization_hours": (
            wallclock_before_finalization / 3600.0
        ),
        "device": CFG.device,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "peak_process_rss_mb_this_session": peak_process_rss_mb,
        "gpu_peak_allocated_mb_this_session": peak_gpu_alloc_mb,
        "gpu_peak_reserved_mb_this_session": peak_gpu_reserved_mb,
        "algorithm_parameters": {
            "num_traversals": CFG.num_traversals,
            "advantage_layers": list(CFG.advantage_network_layers),
            "advantage_train_steps": CFG.advantage_network_train_steps,
            "advantage_learning_rate": CFG.advantage_learning_rate,
            "batch_size_advantage": CFG.batch_size_advantage,
            "advantage_gradient_clip": CFG.advantage_gradient_clip,
            "policy_layers": list(CFG.policy_network_layers),
            "policy_train_steps": CFG.policy_network_train_steps,
            "policy_learning_rate": CFG.policy_learning_rate,
            "batch_size_strategy": CFG.batch_size_strategy,
            "policy_gradient_clip": CFG.policy_gradient_clip,
            "memory_capacity": CFG.memory_capacity,
            "reinitialize_advantage_networks": (
                CFG.reinitialize_advantage_networks
            ),
            "traversal_workers": CFG.traversal_workers,
        },
        "buffers": {
            "advantage_p0": buf_len(solver._advantage_memories[0]),
            "advantage_p1": buf_len(solver._advantage_memories[1]),
            "strategy": buf_len(solver._strategy_memories),
        },
        "node_counter_scope": (
            "DeepCFR external-sampling traversal recursion only; excludes "
            "LBR and SGD minibatch operations."
        ),
        "node_counts": node_counts,
        "node_counter_consistent": counter_consistent,
        "final_policy_loss": final_policy_loss,
        "final_policy": (
            str(final_policy_path)
            if final_policy_path is not None
            else None
        ),
        "model_manifest": str(
            export_dir / "model_manifest.json"
        ),
        "latest_full_recovery": (
            str(latest_recovery_dir(run_dir))
            if latest_recovery_dir(run_dir) is not None
            else None
        ),
        "final_lbr": final_lbr_rows,
        "train_metrics": str(train_csv),
        "lbr_curve": str(lbr_csv),
    }
    atomic_json(run_dir / "summary.json", summary)

    print("\n" + "=" * 112)
    print("TRAINING SESSION FINISHED")
    print("=" * 112)
    print("Stop reason:", stop_reason)
    print(
        "Active DeepCFR training:",
        f"{active_training_seconds/3600:.3f} h",
    )
    print("CFR iterations:", completed_iterations)
    print(
        "Session wall-clock incl. finalization:",
        f"{total_session_wallclock_seconds/3600:.3f} h",
    )
    print(
        "Buffers:",
        f"P0={buf_len(solver._advantage_memories[0]):,}, "
        f"P1={buf_len(solver._advantage_memories[1]):,}, "
        f"strategy={buf_len(solver._strategy_memories):,}",
    )
    print(
        "Total DeepCFR nodes visited:",
        f"{node_counts['total_nodes_visited']:,}",
    )
    print("Node counter consistent:", counter_consistent)
    print("Final inference model:", final_policy_path)
    print("Manifest:", export_dir / "model_manifest.json")
    print("Summary:", run_dir / "summary.json")
    print("Train CSV:", train_csv)
    print("LBR CSV:", lbr_csv)
    print("Run dir:", run_dir)
    print("=" * 112)

    if exception_to_raise is not None:
        raise exception_to_raise


if __name__ == "__main__":
    main()
