# Copyright 2019 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# Modified for practical multi-process traversal collection and safer buffer use.

"""Implements Deep CFR Algorithm with optional parallel traversal collection."""

# pylint: disable=g-explicit-length-test

import collections
import multiprocessing as mp
import os
from typing import Iterable, NamedTuple

import numpy as np
import torch
from torch import nn
import tree as np_tree

from open_spiel.python import policy
from open_spiel.python.algorithms import exploitability
import pyspiel


def set_seed(seed):
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AdvantageMemory(NamedTuple):
  """Advantage network memory buffer."""
  info_state: np.ndarray
  iteration: np.ndarray
  advantage: np.ndarray


class StrategyMemory(NamedTuple):
  """Strategy network memory buffer."""
  info_state: np.ndarray
  iteration: np.ndarray
  strategy_action_probs: np.ndarray


class MLP(nn.Module):
  """A simple network built from nn.Linear layers."""

  def __init__(
      self,
      input_size: int,
      hidden_sizes: Iterable[int],
      output_size: int,
      final_activation: nn.Module = None,
      seed: int = 42,
  ) -> None:
    super().__init__()
    set_seed(seed)

    layers_ = []

    def _create_linear_block(in_features, out_features):
      return nn.Sequential(nn.Linear(in_features, out_features), nn.ReLU())

    for size in hidden_sizes:
      layers_.append(_create_linear_block(input_size, size))
      input_size = size

    layers_.append(nn.LayerNorm(input_size))
    layers_.append(nn.Linear(input_size, output_size))
    if final_activation:
      layers_.append(final_activation)
    self.model = nn.Sequential(*layers_)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.model(x)

  def reset(self):
    @torch.no_grad()
    def weight_reset(m: nn.Module):
      reset_parameters = getattr(m, "reset_parameters", None)
      if callable(reset_parameters):
        m.reset_parameters()

    self.apply(fn=weight_reset)


class ReservoirBuffer:
  """Allows uniform sampling over a stream of data."""

  def __init__(
      self, capacity: np.ndarray, experience: AdvantageMemory | StrategyMemory
  ) -> None:
    self.capacity = capacity
    self.experience = experience
    self.add_calls = np.array(0)

  def __len__(self) -> int:
    return min(self.add_calls.item(), self.capacity.item())

  def __getitem__(self, idx):
    return np_tree.map_structure(lambda data: data[idx], self.experience)

  @classmethod
  def init(
      cls, capacity: int, experience: AdvantageMemory | StrategyMemory
  ) -> "ReservoirBuffer":
    experience_ = np_tree.map_structure(
        lambda x: np.empty((capacity, *x.shape), dtype=x.dtype), experience
    )
    return cls(np.array(capacity), experience_)

  def append(
      self,
      experience: AdvantageMemory | StrategyMemory,
  ) -> None:
    idx = np.random.randint(0, self.add_calls + 1)

    is_full = self.add_calls >= self.capacity
    write_idx = np.where(is_full, idx, self.add_calls)
    should_update = write_idx < self.capacity

    def _inplace(arr, idx_, val):
      arr[idx_] = val

    if should_update:
      np_tree.map_structure(
          lambda buf_leaf, exp_leaf: _inplace(buf_leaf, write_idx, exp_leaf),
          self.experience,
          experience,
      )
    self.add_calls += 1

  def sample(self, num_samples: int) -> AdvantageMemory | StrategyMemory:
    max_size = len(self)
    if max_size < num_samples:
      raise ValueError(
          f"{num_samples} elements could not be sampled from size {max_size}"
      )

    indices = np.random.choice(max_size, size=(num_samples,), replace=False)
    return np_tree.map_structure(lambda data: data[indices], self.experience)

  def shuffle(self) -> None:
    size = len(self)
    if size <= 1:
      return
    permutation = np.random.permutation(size)
    self.experience = np_tree.map_structure(
        lambda x: np.concatenate([x[:size][permutation], x[size:]], axis=0),
        self.experience,
    )

  def clear(self) -> None:
    self.add_calls = np.array(0)


def _slice_buffer_experience(buffer):
  """Return only the initialized prefix of a reservoir buffer."""
  size = len(buffer)
  if size == 0:
    return None
  return np_tree.map_structure(lambda x: x[:size], buffer.experience)


def _load_game_from_spec(game_name, game_params):
  if game_params:
    return pyspiel.load_game(game_name, game_params)
  return pyspiel.load_game(game_name)


def _buffer_to_sample_list(buffer):
  if buffer is None or len(buffer) == 0:
    return []
  return [buffer[i] for i in range(len(buffer))]


def _cpu_state_dict(model):
  return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def _load_state_dict_cpu(model, state_dict):
  model.load_state_dict(state_dict)
  model.eval()


def _safe_policy_probs(probs, legal_actions, num_actions):
  """Project any raw probs into a valid legal-action distribution."""
  probs = np.array(probs, dtype=np.float64)

  if probs.shape[0] != num_actions:
    out = np.zeros(num_actions, dtype=np.float64)
    k = min(num_actions, probs.shape[0])
    out[:k] = probs[:k]
    probs = out

  probs = np.where(np.isfinite(probs), probs, 0.0)
  probs = np.maximum(probs, 0.0)

  legal_probs = np.zeros(num_actions, dtype=np.float64)
  for a in legal_actions:
    legal_probs[a] = probs[a]

  s = legal_probs.sum()
  if s <= 0:
    for a in legal_actions:
      legal_probs[a] = 1.0 / len(legal_actions)
  else:
    legal_probs /= s

  return legal_probs


def _worker_collect_traversals(args):
  """Worker process: collects traversal samples only, no training."""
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

  # Worker must stay CPU-only.
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  np.random.seed(seed)
  torch.manual_seed(seed)

  game = _load_game_from_spec(game_name, game_params)

  worker_solver = DeepCFRSolver(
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
  )
  worker_solver._iteration = iteration

  _load_state_dict_cpu(worker_solver._policy_network, policy_state_dict)
  for p in range(worker_solver._num_players):
    _load_state_dict_cpu(
        worker_solver._advantage_networks[p], advantage_state_dicts[p]
    )

  for _ in range(traversal_count):
    worker_solver._traverse_game_tree(worker_solver._root_node, player)

  adv_samples = _buffer_to_sample_list(worker_solver._advantage_memories[player])
  strat_samples = _buffer_to_sample_list(worker_solver._strategy_memories)
  return adv_samples, strat_samples


class DeepCFRSolver(policy.Policy):
  """Implements a solver for Deep CFR with PyTorch."""

  def __init__(
      self,
      game,
      policy_network_layers=(256, 256),
      advantage_network_layers=(128, 128),
      num_iterations: int = 100,
      num_traversals: int = 20,
      learning_rate: float = 1e-4,
      batch_size_advantage: int = None,
      batch_size_strategy: int = None,
      memory_capacity: int = int(1e6),
      policy_network_train_steps: int = 1,
      advantage_network_train_steps: int = 1,
      reinitialize_advantage_networks: bool = True,
      device: str = "cpu",
      seed: int = 42,
      print_nash_convs: bool = False,
      traversal_workers: int = 1,
      mp_context: str = "spawn",
      game_name: str = None,
      game_params: dict = None,
  ) -> None:
    all_players = list(range(game.num_players()))
    super(DeepCFRSolver, self).__init__(game, all_players)

    self._game = game
    if game.get_type().dynamics == pyspiel.GameType.Dynamics.SIMULTANEOUS:
      raise ValueError("Simultaneous games are not supported.")

    self._batch_size_advantage = batch_size_advantage
    self._batch_size_strategy = batch_size_strategy
    self._policy_network_train_steps = policy_network_train_steps
    self._advantage_network_train_steps = advantage_network_train_steps
    self._num_players = game.num_players()
    self._root_node = self._game.new_initial_state()
    self._embedding_size = len(self._root_node.information_state_tensor(0))
    self._num_iterations = num_iterations
    self._num_traversals = num_traversals
    self._memory_capacity = int(memory_capacity)
    self._reinitialize_advantage_networks = reinitialize_advantage_networks
    self._num_actions = game.num_distinct_actions()
    self._iteration = 1
    self._learning_rate = learning_rate
    self._print_nash_convs = print_nash_convs
    self._device = torch.device(device)

    self._policy_network_layers = tuple(policy_network_layers)
    self._advantage_network_layers = tuple(advantage_network_layers)
    self._seed = seed

    self._traversal_workers = max(1, int(traversal_workers))
    self._mp_context = mp_context

    self._game_name = game_name or game.get_type().short_name
    self._game_params = dict(game_params) if game_params else {}

    self._advantage_memories = [None] * self._num_players
    self._advantage_networks = [
        MLP(
            self._embedding_size,
            list(advantage_network_layers),
            self._num_actions,
            None,
            seed + p,
        ).to(self._device)
        for p in range(self._num_players)
    ]

    self._strategy_memories = None
    self._policy_network = MLP(
        self._embedding_size,
        list(policy_network_layers),
        self._num_actions,
        nn.Softmax(-1),
        seed,
    ).to(self._device)

    self._loss_policy = nn.MSELoss()
    self._optimizer_policy = None
    self._reinitialize_policy_network()

    self._loss_advantages = nn.MSELoss(reduction="mean")
    self._optimizer_advantages = [None] * self._num_players
    for p in range(self._num_players):
      self._reinitialize_advantage_network(p)

  def _get_buffer_init(
      self, capacity: int, data: AdvantageMemory | StrategyMemory
  ) -> ReservoirBuffer:
    return ReservoirBuffer.init(capacity, data)

  @property
  def advantage_buffers(self):
    return self._advantage_memories

  @property
  def strategy_buffer(self):
    return self._strategy_memories

  def _reinitialize_advantage_network(self, player):
    self._advantage_networks[player].reset()
    self._optimizer_advantages[player] = torch.optim.Adam(
        self._advantage_networks[player].parameters(), lr=self._learning_rate
    )

  def _reinitialize_policy_network(self):
    self._policy_network.reset()
    self._optimizer_policy = torch.optim.Adam(
        self._policy_network.parameters(), lr=self._learning_rate
    )

  def _append_to_stategy_buffer(self, data: StrategyMemory) -> None:
    if self._strategy_memories is None:
      self._strategy_memories = self._get_buffer_init(
          self._memory_capacity, data
      )
    self._strategy_memories.append(data)

  def _append_to_advantage_buffer(
      self, player: int, data: AdvantageMemory
  ) -> None:
    if self._advantage_memories[player] is None:
      self._advantage_memories[player] = self._get_buffer_init(
          self._memory_capacity, data
      )
    self._advantage_memories[player].append(data)

  def _append_many_advantage_samples(self, player: int, samples) -> None:
    for sample in samples:
      self._append_to_advantage_buffer(player, sample)

  def _append_many_strategy_samples(self, samples) -> None:
    for sample in samples:
      self._append_to_stategy_buffer(sample)

  def _parallel_collect_traversals(self, player: int) -> None:
    if self._traversal_workers <= 1 or self._num_traversals <= 1:
      for _ in range(self._num_traversals):
        self._traverse_game_tree(self._root_node, player)
      return

    worker_count = min(self._traversal_workers, self._num_traversals)
    base = self._num_traversals // worker_count
    rem = self._num_traversals % worker_count
    counts = [base + (1 if i < rem else 0) for i in range(worker_count)]

    solver_kwargs = {
        "policy_network_layers": self._policy_network_layers,
        "advantage_network_layers": self._advantage_network_layers,
        "learning_rate": self._learning_rate,
        "batch_size_advantage": self._batch_size_advantage,
        "batch_size_strategy": self._batch_size_strategy,
        "memory_capacity": max(1024, self._memory_capacity // worker_count),
    }

    policy_state_dict = _cpu_state_dict(self._policy_network)
    advantage_state_dicts = [
        _cpu_state_dict(net) for net in self._advantage_networks
    ]

    args = []
    base_seed = self._seed + self._iteration * 10000 + player * 1000
    for worker_id, count in enumerate(counts):
      args.append((
          self._game_name,
          self._game_params,
          player,
          count,
          solver_kwargs,
          self._iteration,
          policy_state_dict,
          advantage_state_dicts,
          base_seed + worker_id,
      ))

    ctx = mp.get_context(self._mp_context)
    with ctx.Pool(processes=worker_count) as pool:
      results = pool.map(_worker_collect_traversals, args)

    for adv_samples, strat_samples in results:
      self._append_many_advantage_samples(player, adv_samples)
      self._append_many_strategy_samples(strat_samples)

  def solve(self) -> tuple[nn.Module, list[list[float]], float]:
    advantage_losses = collections.defaultdict(list)

    for _ in range(self._num_iterations):
      if self._print_nash_convs:
        policy_loss = self._learn_strategy_network()
        average_policy = policy.tabular_policy_from_callable(
            self._game, self.action_probabilities
        )
        conv = exploitability.nash_conv(self._game, average_policy)
        print(
            f"NashConv @ {self._iteration} = {conv} | "
            f"Policy loss = {policy_loss}"
        )
        self._reinitialize_policy_network()

      for p in range(self._num_players):
        self._parallel_collect_traversals(player=p)

        if self._reinitialize_advantage_networks:
          self._reinitialize_advantage_network(p)

        advantage_losses[p].append(self._learn_advantage_network(p))

      self._iteration += 1

    policy_loss = self._learn_strategy_network()
    return self._policy_network, advantage_losses, policy_loss

  def _traverse_game_tree(self, state, player):
    expected_payoff = collections.defaultdict(float)

    if state.is_terminal():
      return state.returns()[player]

    elif state.is_chance_node():
      chance_outcome, chance_proba = zip(*state.chance_outcomes())
      action = np.random.choice(chance_outcome, p=chance_proba)
      return self._traverse_game_tree(state.child(action), player)

    elif state.current_player() == player:
      sampled_regret = collections.defaultdict(float)
      _, strategy = self._sample_action_from_advantage(state, player)

      for action in state.legal_actions():
        expected_payoff[action] = self._traverse_game_tree(
            state.child(action), player
        )

      cfv = 0.0
      for a_ in state.legal_actions():
        cfv += strategy[a_] * expected_payoff[a_]

      for action in state.legal_actions():
        sampled_regret[action] = expected_payoff[action] - cfv

      sampled_regret_arr = [0.0] * self._num_actions
      for action in sampled_regret:
        sampled_regret_arr[action] = sampled_regret[action]

      data = AdvantageMemory(
          np.array(state.information_state_tensor(), dtype=np.float32),
          np.array(self._iteration, dtype=np.int32).reshape(1,),
          np.array(sampled_regret_arr, dtype=np.float32),
      )

      self._append_to_advantage_buffer(player, data)
      return cfv

    else:
      other_player = state.current_player()
      _, strategy = self._sample_action_from_advantage(state, other_player)

      probs = _safe_policy_probs(
          strategy, state.legal_actions(), self._num_actions
      )
      sampled_action = np.random.choice(range(self._num_actions), p=probs)

      data = StrategyMemory(
          np.array(state.information_state_tensor(), dtype=np.float32),
          np.array(self._iteration, dtype=np.int32).reshape(1,),
          np.array(strategy, dtype=np.float32),
      )
      self._append_to_stategy_buffer(data)

      return self._traverse_game_tree(state.child(sampled_action), player)

  @torch.inference_mode()
  def _sample_action_from_advantage(self, state, player):
    del player
    info_state = state.information_state_tensor()
    legal_actions = state.legal_actions()
    current_player = state.current_player()

    state_tensor = torch.tensor(
        np.expand_dims(info_state, axis=0),
        dtype=torch.float32,
        device=self._device,
    )

    raw_advantages = (
        self._advantage_networks[current_player](state_tensor)[0]
        .detach()
        .cpu()
        .numpy()
    )

    raw_advantages = np.where(np.isfinite(raw_advantages), raw_advantages, 0.0)
    advantages = [max(0.0, adv) for adv in raw_advantages]
    cumulative_regret = np.sum([advantages[a] for a in legal_actions])

    matched_regrets = np.array([0.0] * self._num_actions, dtype=np.float32)
    if cumulative_regret > 0.0:
      for action in legal_actions:
        matched_regrets[action] = advantages[action] / cumulative_regret
    else:
      best_action = max(legal_actions, key=lambda a: raw_advantages[a])
      matched_regrets[best_action] = 1.0

    return advantages, matched_regrets

  @torch.inference_mode()
  def action_probabilities(self, state, player_id=None):
    del player_id
    legal_actions = state.legal_actions()

    info_state_vector = np.array(
        state.information_state_tensor(), dtype=np.float32
    )
    if len(info_state_vector.shape) == 1:
      info_state_vector = np.expand_dims(info_state_vector, axis=0)

    probs = (
        self._policy_network(
            torch.tensor(
                info_state_vector, dtype=torch.float32, device=self._device
            )
        )
        .detach()
        .cpu()
        .numpy()[0]
    )

    legal_probs = np.array([probs[a] for a in legal_actions], dtype=np.float64)
    legal_probs = np.where(np.isfinite(legal_probs), legal_probs, 0.0)
    s = legal_probs.sum()
    if s <= 0:
      legal_probs = np.ones(len(legal_actions), dtype=np.float64) / len(
          legal_actions
      )
    else:
      legal_probs /= s

    return {a: legal_probs[i] for i, a in enumerate(legal_actions)}

  def _learn_advantage_network(self, player):
    if self._advantage_memories[player] is None:
      return None

    loss_advantages = None
    for _ in range(self._advantage_network_train_steps):
      if self._batch_size_advantage:
        if self._batch_size_advantage > len(self._advantage_memories[player]):
          return None
        samples = self._advantage_memories[player].sample(
            self._batch_size_advantage
        )
      else:
        self._advantage_memories[player].shuffle()
        samples = _slice_buffer_experience(self._advantage_memories[player])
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

      self._optimizer_advantages[player].zero_grad()

      iters = torch.tensor(
          samples.iteration, dtype=torch.float32, device=self._device
      ).sqrt()
      outputs = self._advantage_networks[player](
          torch.tensor(
              samples.info_state, dtype=torch.float32, device=self._device
          )
      )
      advantages = torch.tensor(
          samples.advantage, dtype=torch.float32, device=self._device
      )

      loss_advantages = self._loss_advantages(iters * outputs, iters * advantages)

      if not torch.isfinite(loss_advantages):
        raise ValueError(
            f"Non-finite advantage loss for player {player}: "
            f"{loss_advantages.detach().cpu().item()}"
        )

      loss_advantages.backward()
      torch.nn.utils.clip_grad_norm_(
          self._advantage_networks[player].parameters(), max_norm=5.0
      )
      self._optimizer_advantages[player].step()

    return None if loss_advantages is None else loss_advantages.detach().cpu().item()

  def _learn_strategy_network(self):
    if self._strategy_memories is None:
      return None

    loss_strategy = None
    for _ in range(self._policy_network_train_steps):
      if self._batch_size_strategy:
        if self._batch_size_strategy > len(self._strategy_memories):
          return None
        samples = self._strategy_memories.sample(self._batch_size_strategy)
      else:
        self._strategy_memories.shuffle()
        samples = _slice_buffer_experience(self._strategy_memories)
        if samples is None:
          return None

      if len(samples.info_state) == 0:
        return None

      if not np.isfinite(samples.info_state).all():
        raise ValueError("NaN/Inf in strategy samples.info_state")
      if not np.isfinite(samples.strategy_action_probs).all():
        raise ValueError("NaN/Inf in strategy samples.strategy_action_probs")
      if not np.isfinite(samples.iteration).all():
        raise ValueError("NaN/Inf in strategy samples.iteration")

      self._optimizer_policy.zero_grad()

      iters = torch.tensor(
          samples.iteration, dtype=torch.float32, device=self._device
      ).sqrt()
      outputs = self._policy_network(
          torch.tensor(
              samples.info_state, dtype=torch.float32, device=self._device
          )
      )
      ac_probs = torch.tensor(
          samples.strategy_action_probs, dtype=torch.float32, device=self._device
      ).squeeze()

      loss_strategy = self._loss_policy(iters * outputs, iters * ac_probs)

      if not torch.isfinite(loss_strategy):
        raise ValueError(
            f"Non-finite policy loss: {loss_strategy.detach().cpu().item()}"
        )

      loss_strategy.backward()
      torch.nn.utils.clip_grad_norm_(
          self._policy_network.parameters(), max_norm=5.0
      )
      self._optimizer_policy.step()

    return None if loss_strategy is None else loss_strategy.detach().cpu().item()