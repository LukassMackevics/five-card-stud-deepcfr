// Copyright 2026
//
// Five-Card Stud Local Best Response (LBR) evaluator core.
//
// This is a game-specific implementation of the one-step Local Best Response
// idea from:
//   V. Lisy and M. Bowling,
//   "Equilibrium Approximation Quality of Current No-Limit Poker Bots",
//   AAAI 2017 / arXiv:1612.07547.
//
// The core deliberately does NOT own or call a neural network. Python provides
// the evaluated policy probabilities for all feasible opponent hidden cards.
// This keeps the expensive poker simulation in C++ while allowing the trained
// DeepCFR policy to stay in PyTorch.

#ifndef OPEN_SPIEL_GAMES_FIVE_CARD_STUD_FIVE_CARD_STUD_LBR_H_
#define OPEN_SPIEL_GAMES_FIVE_CARD_STUD_FIVE_CARD_STUD_LBR_H_

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "open_spiel/games/five_card_stud/five_card_stud.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace five_card_stud {
namespace lbr {

struct LBRConfig {
  // Number of Monte Carlo check-down rollouts when exact enumeration is too
  // expensive. Only independent, evaluator-internal random samples are used;
  // the real future cards of the evaluated hand are never inspected.
  int rollout_samples = 256;

  // If the number of remaining ordered chance-card sequences is at most this
  // threshold, check-down value is enumerated exactly.
  // 5-card Stud examples:
  //   after 8 dealt cards: 16*15 = 240  -> exact with default threshold;
  //   after 6 dealt cards: 18*17*16*15 = 73440 -> sampled by default.
  std::uint64_t exact_enumeration_cap = 5000;

  // LBR can intentionally check/call during early rounds, as suggested by
  // Lisy & Bowling for greedy LBR. 0 = use LBR on every betting round,
  // 2 = force check/call on rounds 0 and 1, then use LBR on rounds 2 and 3.
  int start_round = 0;

  // Numerical threshold for opponent-range support and Bayes normalization.
  double range_epsilon = 1e-12;
};

struct PolicyQueryBatch {
  // One row per feasible opponent hidden card.
  std::vector<int> hidden_cards;

  // DeepCFR information-state tensors for the opponent, one per hidden card.
  std::vector<std::vector<float>> information_state_tensors;

  // Legal actions are public-state dependent in this game and therefore are
  // the same for all rows in this batch.
  std::vector<Action> legal_actions;
};

struct RangeUpdateResult {
  std::vector<double> range;
  // P(observed action | current range), before normalization.
  double evidence_probability = 0.0;
  // True only when all supplied likelihoods were numerically zero and the
  // previous range had to be retained.
  bool used_fallback = false;
};

struct ActionEvaluation {
  Action best_action = kInvalidAction;

  // Indices are the Five-Card Stud action ids:
  //   0 = fold, 1 = check/call, 2 = bet/raise.
  // Illegal / intentionally disabled actions are -infinity.
  std::vector<double> action_values;

  std::vector<Action> legal_actions;
  int num_candidate_hands = 0;
};

class FiveCardStudLBRCore {
 public:
  explicit FiveCardStudLBRCore(const LBRConfig& config = LBRConfig());

  const LBRConfig& config() const { return config_; }

  // Uniform prior over all opponent hidden cards compatible with the
  // information available to lbr_player. The actual opponent hidden card is
  // deliberately NOT treated as known.
  std::vector<double> InitialRange(const State& state,
                                   Player lbr_player) const;

  // Removes newly exposed/dead cards and renormalizes. If all mass is lost
  // because of numerical issues, a uniform distribution over feasible cards
  // is used.
  std::vector<double> MaskAndNormalizeRange(
      const State& state, Player lbr_player,
      const std::vector<double>& range) const;

  // Builds the policy-query batch when it is already the opponent's turn.
  PolicyQueryBatch BuildOpponentPolicyQuery(
      const State& state, Player lbr_player,
      const std::vector<double>& range) const;

  // Builds the opponent policy-query batch after hypothetically applying one
  // LBR action (normally kRaise). The action must lead immediately to an
  // opponent decision node.
  PolicyQueryBatch BuildOpponentPolicyQueryAfterLBRAction(
      const State& state, Player lbr_player, Action lbr_action,
      const std::vector<double>& range) const;

  // Bayesian range update:
  //   pi'(h) proportional to pi(h) * sigma(observed_action | h).
  //
  // action_probabilities[row][action] must correspond to hidden_cards[row].
  RangeUpdateResult BayesUpdate(
      const State& state, Player lbr_player,
      const std::vector<double>& range,
      const std::vector<int>& hidden_cards,
      const std::vector<std::vector<double>>& action_probabilities,
      Action observed_action) const;

  // Whether a raise policy query is required for the current LBR node.
  bool ShouldConsiderRaise(const State& state, Player lbr_player) const;

  // Evaluates all legal local actions.
  //
  // For raise, action_probabilities_after_raise contains the evaluated
  // opponent policy at the node immediately after the hypothetical raise.
  // Only P(fold|h) is needed by one-step LBR; the rest of the probability
  // vector is still accepted for diagnostics / consistency.
  //
  // The future-value heuristic is "check/call to showdown". Actual evaluation
  // play is NOT forced to check/call after this choice; this assumption is used
  // only to select the current LBR action.
  ActionEvaluation EvaluateActions(
      const State& state, Player lbr_player,
      const std::vector<double>& range,
      const std::vector<int>& hidden_cards_after_raise,
      const std::vector<std::vector<double>>&
          action_probabilities_after_raise,
      std::uint64_t rollout_seed) const;

 private:
  void ValidateState(const State& state, Player lbr_player) const;

  std::array<bool, kDeckSize> KnownCards(
      const State& state, Player lbr_player) const;

  std::vector<int> CandidateHiddenCards(
      const State& state, Player lbr_player,
      const std::vector<double>& normalized_range) const;

  std::unique_ptr<State> RebuildWithOpponentHidden(
      const State& state, Player lbr_player, int opponent_hidden_card) const;

  PolicyQueryBatch BuildPolicyQueryInternal(
      const State& state, Player lbr_player,
      const std::vector<double>& range, bool apply_lbr_action,
      Action lbr_action) const;

  double CheckdownValue(const State& state, Player lbr_player,
                        std::uint64_t seed) const;
  double ExactCheckdownValue(const State& state,
                             Player lbr_player) const;
  double SampledCheckdownValue(const State& state, Player lbr_player,
                               std::uint64_t seed) const;

  std::uint64_t FutureChanceLeafCount(const State& state) const;
  Action SampleChanceAction(const State& state,
                            std::mt19937_64* rng) const;

  static bool IsLegal(const State& state, Action action);
  static double ClampProbability(double value);
  static std::uint64_t MixSeed(std::uint64_t x);

  LBRConfig config_;
};

}  // namespace lbr
}  // namespace five_card_stud
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_FIVE_CARD_STUD_FIVE_CARD_STUD_LBR_H_
