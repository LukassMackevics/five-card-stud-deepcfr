from __future__ import annotations

"""Final Hybrid DeepCFR agent.

R1-R2: frozen DeepCFR blueprint.
R3:    Monte Carlo action-value refinement with Hybrid-R4 continuation,
       blended 70% online / 30% blueprint by default.
R4:    exact action-value enumeration over the inferred opponent hidden-card
       range, blended 90% online / 10% blueprint by default.

The online component is an empirical local refinement method; it is not a safe
subgame-solving algorithm and does not provide a Nash/exploitability guarantee.
"""

from dataclasses import asdict
import gc
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

# One OpenSpiel/DeepCFR process per MC worker.  Prevent BLAS/OpenMP from
# spawning nested thread pools inside each worker and oversubscribing the CPU.
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import numpy as np
import pyspiel

from agents.common import BaseAgent, PolicyOutput, stable_u64
from agents.deepcfr import DeepCFRAgent
from agents.online_refinement import (
    OnlineRefinementConfig,
    argmax_action,
    blend_probs,
    l1_distance,
    mc_rollout_once,
    parse_round,
    replay_history,
    r4_exact_hybrid_probs,
    softmax_q,
)


_WORKER_GAME = None
_WORKER_BLUEPRINT = None
_WORKER_CFG = None


def _available_memory_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return float("nan")


def _init_worker(game_spec: str, model_path: str, device: str, cfg_dict: dict):
    global _WORKER_GAME, _WORKER_BLUEPRINT, _WORKER_CFG
    _WORKER_GAME = pyspiel.load_game(game_spec)
    _WORKER_BLUEPRINT = DeepCFRAgent(model_path, device=device)
    _WORKER_CFG = OnlineRefinementConfig(**cfg_dict)


def _worker_ping(_=None):
    time.sleep(0.01)
    return os.getpid()


def _mc_shard_worker(task) -> dict:
    record, seeds = task
    game = _WORKER_GAME
    blueprint = _WORKER_BLUEPRINT
    cfg = _WORKER_CFG

    history = record["history"]
    hero = int(record["hero"])
    state = replay_history(game, history)
    legal = [int(a) for a in state.legal_actions()]
    sums = {a: 0.0 for a in legal}
    sums2 = {a: 0.0 for a in legal}
    range_cache: dict = {}
    r4_cache: dict = {}

    started = time.perf_counter()
    for seed in seeds:
        seed = int(seed)
        for action in legal:
            value = mc_rollout_once(
                game,
                blueprint,
                history,
                hero,
                action,
                cfg,
                seed,
                range_cache=range_cache,
                r4_cache=r4_cache,
            )
            sums[action] += float(value)
            sums2[action] += float(value) * float(value)

    return {
        "count": int(len(seeds)),
        "sums": sums,
        "sums2": sums2,
        "worker_seconds": float(time.perf_counter() - started),
        "pid": int(os.getpid()),
    }


def _split_round_robin(values: np.ndarray, workers: int) -> list[list[int]]:
    chunks: list[list[int]] = [[] for _ in range(int(workers))]
    for index, value in enumerate(values):
        chunks[index % int(workers)].append(int(value))
    return chunks


class _RecyclingPool:
    def __init__(
        self,
        *,
        game_spec: str,
        model_path: Path,
        device: str,
        cfg: OnlineRefinementConfig,
        workers: int,
        recycle_after_decisions: int = 24,
        recycle_below_gib: float = 5.0,
    ):
        self.game_spec = str(game_spec)
        self.model_path = Path(model_path)
        self.device = str(device)
        self.cfg = cfg
        self.workers = int(workers)
        self.recycle_after_decisions = int(recycle_after_decisions)
        self.recycle_below_gib = float(recycle_below_gib)
        self.context = mp.get_context("spawn")
        self.pool = None
        self.generation = 0
        self.decisions = 0
        self._start("initial")

    def _start(self, reason: str) -> None:
        if self.pool is not None:
            try:
                self.pool.close()
                self.pool.join()
            except Exception:
                try:
                    self.pool.terminate()
                    self.pool.join()
                except Exception:
                    pass
            self.pool = None
            gc.collect()

        self.generation += 1
        self.decisions = 0
        memory = _available_memory_gib()
        print(
            f"[HYBRID-POOL] start generation={self.generation} reason={reason} "
            f"MemAvailable={memory:.2f} GiB",
            flush=True,
        )
        self.pool = self.context.Pool(
            self.workers,
            initializer=_init_worker,
            initargs=(
                self.game_spec,
                str(self.model_path.resolve()),
                self.device,
                asdict(self.cfg),
            ),
        )

        pids = set()
        for _ in range(4):
            pids.update(self.pool.map(_worker_ping, range(self.workers * 2), chunksize=1))
            if len(pids) >= self.workers:
                break
        print(
            f"[HYBRID-POOL] ready generation={self.generation} workers_seen={len(pids)}",
            flush=True,
        )

    def acquire(self):
        memory = _available_memory_gib()
        if self.decisions >= self.recycle_after_decisions:
            self._start(f"scheduled_after_{self.decisions}_decisions")
        elif math.isfinite(memory) and memory < self.recycle_below_gib:
            self._start(f"memory_guard_{memory:.2f}GiB")
        return self.pool, int(self.generation)

    def mark_complete(self) -> None:
        self.decisions += 1

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


class HybridDeepCFRAgent(BaseAgent):
    name = "HybridDeepCFR"

    def __init__(
        self,
        *,
        game_spec: str,
        model_path: str | Path,
        device: str = "cpu",
        workers: int = 16,
        seed: int = 20261115,
        config: OnlineRefinementConfig | None = None,
    ):
        self.game_spec = str(game_spec)
        self.game = pyspiel.load_game(self.game_spec)
        self.model_path = Path(model_path)
        self.device = str(device)
        self.workers = int(workers)
        self.seed = int(seed)
        self.config = config or OnlineRefinementConfig()

        self.blueprint = DeepCFRAgent(self.model_path, device=self.device)
        self._pool = _RecyclingPool(
            game_spec=self.game_spec,
            model_path=self.model_path,
            device=self.device,
            cfg=self.config,
            workers=self.workers,
        )
        self._r4_cache: dict = {}
        self._fallback_rng = np.random.default_rng(self.seed)

    def reset_hand(self) -> None:
        self._r4_cache = {}

    def close(self) -> None:
        self._pool.close()

    def _r3_policy(self, state, player: int, decision_seed: int) -> PolicyOutput:
        cfg = self.config
        budget = int(cfg.mc_budget)
        rng = np.random.default_rng(
            stable_u64(self.seed, "r3_mc", int(decision_seed))
        )
        seeds = rng.integers(
            1,
            np.iinfo(np.int64).max,
            size=budget,
            dtype=np.int64,
        )
        chunks = _split_round_robin(seeds, self.workers)
        record = {
            "history": [int(a) for a in state.history()],
            "hero": int(player),
        }

        pool, generation = self._pool.acquire()
        started = time.perf_counter()
        parts = pool.map(
            _mc_shard_worker,
            [(record, chunk) for chunk in chunks],
            chunksize=1,
        )
        latency = float(time.perf_counter() - started)
        self._pool.mark_complete()

        legal = [int(a) for a in state.legal_actions()]
        sampled = sum(int(part["count"]) for part in parts)
        if sampled != budget:
            raise RuntimeError(f"R3 MC sampled {sampled}, expected {budget}.")

        q_values = {
            action: sum(float(part["sums"].get(action, 0.0)) for part in parts) / sampled
            for action in legal
        }
        online = softmax_q(q_values, cfg.online_temperature)
        blueprint = self.blueprint.probs(state, int(player))
        deployed = blend_probs(blueprint, online, cfg.lambda3, legal)

        return PolicyOutput(
            deployed,
            {
                "phase": "r3_mc",
                "continuation": "hybrid_r4",
                "latency_ms": 1000.0 * latency,
                "pool_generation": generation,
                "unique_worker_pids": len({int(part["pid"]) for part in parts}),
                "budget": budget,
                "q_values": {str(a): float(q_values[a]) for a in legal},
                "blueprint_policy": {str(a): float(blueprint.get(a, 0.0)) for a in legal},
                "online_policy": {str(a): float(online.get(a, 0.0)) for a in legal},
                "lambda": float(cfg.lambda3),
                "l1_vs_blueprint": l1_distance(blueprint, deployed, legal),
                "argmax_changed": int(argmax_action(blueprint) != argmax_action(deployed)),
            },
        )

    def _r4_policy(self, state, player: int) -> PolicyOutput:
        legal = [int(a) for a in state.legal_actions()]
        blueprint = self.blueprint.probs(state, int(player))
        started = time.perf_counter()
        deployed = r4_exact_hybrid_probs(
            self.game,
            self.blueprint,
            state,
            int(player),
            self.config,
            self._r4_cache,
        )
        latency = float(time.perf_counter() - started)
        return PolicyOutput(
            deployed,
            {
                "phase": "r4_exact",
                "latency_ms": 1000.0 * latency,
                "blueprint_policy": {str(a): float(blueprint.get(a, 0.0)) for a in legal},
                "deployed_policy": {str(a): float(deployed.get(a, 0.0)) for a in legal},
                "lambda": float(self.config.lambda4),
                "l1_vs_blueprint": l1_distance(blueprint, deployed, legal),
                "argmax_changed": int(argmax_action(blueprint) != argmax_action(deployed)),
            },
        )

    def action_probabilities(
        self,
        state,
        player: int,
        *,
        decision_seed: int | None = None,
    ) -> PolicyOutput:
        player = int(player)
        round_index = parse_round(state, player)

        if round_index < 2:
            out = self.blueprint.action_probabilities(state, player)
            return PolicyOutput(out.probs, {**out.info, "phase": "blueprint_r1_r2"})

        if decision_seed is None:
            decision_seed = int(self._fallback_rng.integers(1, np.iinfo(np.int64).max))

        if round_index == 2:
            return self._r3_policy(state, player, int(decision_seed))
        if round_index == 3:
            return self._r4_policy(state, player)
        raise RuntimeError(f"Unexpected betting round: {round_index}")
