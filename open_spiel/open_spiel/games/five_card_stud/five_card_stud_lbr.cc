// Copyright 2026
//
// See five_card_stud_lbr.h for design and references.

#include "open_spiel/games/five_card_stud/five_card_stud_lbr.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace five_card_stud {
namespace lbr {
namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

Player Opponent(Player player) {
  SPIEL_CHECK_TRUE(player == 0 || player == 1);
  return 1 - player;
}

}  // namespace

FiveCardStudLBRCore::FiveCardStudLBRCore(const LBRConfig& config)
    : config_(config) {
  SPIEL_CHECK_GT(config_.rollout_samples, 0);
  SPIEL_CHECK_GE(config_.start_round, 0);
  SPIEL_CHECK_LE(config_.start_round, 4);
  SPIEL_CHECK_GT(config_.range_epsilon, 0.0);
}

void FiveCardStudLBRCore::ValidateState(const State& state,
                                       Player lbr_player) const {
  SPIEL_CHECK_TRUE(lbr_player == 0 || lbr_player == 1);
  SPIEL_CHECK_EQ(state.GetGame()->NumPlayers(), 2);
  SPIEL_CHECK_EQ(state.GetGame()->GetType().short_name, "five_card_stud");

  // The LBR evaluator is only meaningful after the first four cards have been
  // dealt and the first betting node exists.
  const auto& stud = down_cast<const FiveCardStudState&>(state);
  SPIEL_CHECK_GE(stud.total_dealt(), 4);
}

std::array<bool, kDeckSize> FiveCardStudLBRCore::KnownCards(
    const State& state, Player lbr_player) const {
  ValidateState(state, lbr_player);
  const auto& stud = down_cast<const FiveCardStudState&>(state);
  const Player opponent = Opponent(lbr_player);

  std::array<bool, kDeckSize> known{};
  known.fill(false);

  // LBR knows all of its own already-dealt cards, including its private card.
  for (int slot = 0; slot < 5; ++slot) {
    const int card = stud.player_cards()[lbr_player][slot];
    if (card != kInvalidCard) {
      SPIEL_CHECK_GE(card, 0);
      SPIEL_CHECK_LT(card, kDeckSize);
      known[card] = true;
    }
  }

  // LBR knows only the opponent's exposed cards. Slot 0 is the opponent's
  // private card and MUST NOT be used here.
  for (int slot = 1; slot < 5; ++slot) {
    const int card = stud.player_cards()[opponent][slot];
    if (card != kInvalidCard) {
      SPIEL_CHECK_GE(card, 0);
      SPIEL_CHECK_LT(card, kDeckSize);
      known[card] = true;
    }
  }

  return known;
}

std::vector<double> FiveCardStudLBRCore::InitialRange(
    const State& state, Player lbr_player) const {
  std::vector<double> range(kDeckSize, 1.0);
  return MaskAndNormalizeRange(state, lbr_player, range);
}

std::vector<double> FiveCardStudLBRCore::MaskAndNormalizeRange(
    const State& state, Player lbr_player,
    const std::vector<double>& range) const {
  ValidateState(state, lbr_player);
  SPIEL_CHECK_EQ(range.size(), kDeckSize);

  const auto known = KnownCards(state, lbr_player);
  std::vector<double> out(kDeckSize, 0.0);

  double total = 0.0;
  for (int card = 0; card < kDeckSize; ++card) {
    if (known[card]) continue;
    const double p =
        std::isfinite(range[card]) ? std::max(0.0, range[card]) : 0.0;
    out[card] = p;
    total += p;
  }

  if (total <= config_.range_epsilon) {
    int count = 0;
    for (int card = 0; card < kDeckSize; ++card) {
      if (!known[card]) ++count;
    }
    SPIEL_CHECK_GT(count, 0);
    const double uniform = 1.0 / static_cast<double>(count);
    for (int card = 0; card < kDeckSize; ++card) {
      if (!known[card]) out[card] = uniform;
    }
    return out;
  }

  for (double& p : out) p /= total;
  return out;
}

std::vector<int> FiveCardStudLBRCore::CandidateHiddenCards(
    const State& state, Player lbr_player,
    const std::vector<double>& normalized_range) const {
  SPIEL_CHECK_EQ(normalized_range.size(), kDeckSize);
  const auto known = KnownCards(state, lbr_player);

  std::vector<int> cards;
  cards.reserve(kDeckSize);
  for (int card = 0; card < kDeckSize; ++card) {
    if (!known[card] && normalized_range[card] > config_.range_epsilon) {
      cards.push_back(card);
    }
  }
  SPIEL_CHECK_FALSE(cards.empty());
  return cards;
}

bool FiveCardStudLBRCore::IsLegal(const State& state, Action action) {
  const auto legal = state.LegalActions();
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

std::unique_ptr<State> FiveCardStudLBRCore::RebuildWithOpponentHidden(
    const State& state, Player lbr_player,
    int opponent_hidden_card) const {
  ValidateState(state, lbr_player);
  SPIEL_CHECK_GE(opponent_hidden_card, 0);
  SPIEL_CHECK_LT(opponent_hidden_card, kDeckSize);

  const Player opponent = Opponent(lbr_player);
  const auto history = state.History();

  // FiveCardStudState::DealTargetForIndex fixes:
  // history[0] = P0 hidden, history[1] = P1 hidden.
  SPIEL_CHECK_GE(history.size(), 4);
  const int hidden_history_index = opponent;

  std::unique_ptr<State> rebuilt = state.GetGame()->NewInitialState();

  for (int i = 0; i < history.size(); ++i) {
    Action action = history[i];
    if (i == hidden_history_index) {
      action = opponent_hidden_card;
    }

    if (!IsLegal(*rebuilt, action)) {
      SpielFatalError(absl::StrCat(
          "LBR counterfactual reconstruction produced an illegal action. "
          "history_index=", i, " action=", action,
          " candidate_hidden=", opponent_hidden_card,
          " rebuilt_state=", rebuilt->ToString()));
    }
    rebuilt->ApplyAction(action);
  }

  return rebuilt;
}

PolicyQueryBatch FiveCardStudLBRCore::BuildPolicyQueryInternal(
    const State& state, Player lbr_player,
    const std::vector<double>& range, bool apply_lbr_action,
    Action lbr_action) const {
  ValidateState(state, lbr_player);
  const Player opponent = Opponent(lbr_player);

  if (apply_lbr_action) {
    SPIEL_CHECK_EQ(state.CurrentPlayer(), lbr_player);
    SPIEL_CHECK_TRUE(IsLegal(state, lbr_action));
  } else {
    SPIEL_CHECK_EQ(state.CurrentPlayer(), opponent);
  }

  const auto normalized =
      MaskAndNormalizeRange(state, lbr_player, range);
  const auto candidates =
      CandidateHiddenCards(state, lbr_player, normalized);

  PolicyQueryBatch batch;
  batch.hidden_cards = candidates;
  batch.information_state_tensors.reserve(candidates.size());

  bool first = true;
  for (int hidden : candidates) {
    std::unique_ptr<State> cf =
        RebuildWithOpponentHidden(state, lbr_player, hidden);

    if (apply_lbr_action) {
      cf->ApplyAction(lbr_action);
      if (cf->IsTerminal() || cf->CurrentPlayer() != opponent) {
        SpielFatalError(
            "The hypothetical LBR action did not lead to an immediate "
            "opponent decision node. For one-step LBR this method should "
            "normally be called only for BET/RAISE.");
      }
    }

    SPIEL_CHECK_EQ(cf->CurrentPlayer(), opponent);

    const auto legal = cf->LegalActions();
    if (first) {
      batch.legal_actions = legal;
      first = false;
    } else {
      SPIEL_CHECK_TRUE(legal == batch.legal_actions);
    }

    batch.information_state_tensors.push_back(
        cf->InformationStateTensor(opponent));
  }

  SPIEL_CHECK_EQ(batch.hidden_cards.size(),
                 batch.information_state_tensors.size());
  return batch;
}

PolicyQueryBatch FiveCardStudLBRCore::BuildOpponentPolicyQuery(
    const State& state, Player lbr_player,
    const std::vector<double>& range) const {
  return BuildPolicyQueryInternal(
      state, lbr_player, range, false, kInvalidAction);
}

PolicyQueryBatch
FiveCardStudLBRCore::BuildOpponentPolicyQueryAfterLBRAction(
    const State& state, Player lbr_player, Action lbr_action,
    const std::vector<double>& range) const {
  return BuildPolicyQueryInternal(
      state, lbr_player, range, true, lbr_action);
}

double FiveCardStudLBRCore::ClampProbability(double value) {
  if (!std::isfinite(value)) return 0.0;
  return std::max(0.0, std::min(1.0, value));
}

RangeUpdateResult FiveCardStudLBRCore::BayesUpdate(
    const State& state, Player lbr_player,
    const std::vector<double>& range,
    const std::vector<int>& hidden_cards,
    const std::vector<std::vector<double>>& action_probabilities,
    Action observed_action) const {
  ValidateState(state, lbr_player);
  SPIEL_CHECK_EQ(hidden_cards.size(), action_probabilities.size());
  SPIEL_CHECK_GE(observed_action, 0);
  SPIEL_CHECK_LT(observed_action, state.GetGame()->NumDistinctActions());

  const auto prior =
      MaskAndNormalizeRange(state, lbr_player, range);

  std::vector<double> posterior(kDeckSize, 0.0);
  double evidence = 0.0;

  for (int row = 0; row < hidden_cards.size(); ++row) {
    const int hidden = hidden_cards[row];
    SPIEL_CHECK_GE(hidden, 0);
    SPIEL_CHECK_LT(hidden, kDeckSize);
    SPIEL_CHECK_GT(action_probabilities[row].size(), observed_action);

    const double likelihood =
        ClampProbability(action_probabilities[row][observed_action]);
    const double mass = prior[hidden] * likelihood;
    posterior[hidden] += mass;
    evidence += mass;
  }

  RangeUpdateResult result;
  result.evidence_probability = evidence;

  if (evidence <= config_.range_epsilon) {
    // A neural policy can occasionally underflow to exact zero on every
    // candidate. Retaining the previous valid belief is safer than inventing
    // information from a numerically impossible observation.
    result.range = prior;
    result.used_fallback = true;
    return result;
  }

  for (double& p : posterior) p /= evidence;
  result.range = std::move(posterior);
  result.used_fallback = false;
  return result;
}

bool FiveCardStudLBRCore::ShouldConsiderRaise(
    const State& state, Player lbr_player) const {
  ValidateState(state, lbr_player);
  if (state.IsTerminal() || state.IsChanceNode()) return false;
  if (state.CurrentPlayer() != lbr_player) return false;

  const auto& stud = down_cast<const FiveCardStudState&>(state);
  if (stud.betting_round() < config_.start_round) return false;
  return IsLegal(state, ActionType::kRaise);
}

std::uint64_t FiveCardStudLBRCore::FutureChanceLeafCount(
    const State& state) const {
  if (state.IsTerminal()) return 1;

  const auto& stud = down_cast<const FiveCardStudState&>(state);
  const int dealt = stud.total_dealt();
  SPIEL_CHECK_GE(dealt, 0);
  SPIEL_CHECK_LE(dealt, 10);

  int remaining_deals = 10 - dealt;
  int remaining_cards = kDeckSize - dealt;

  std::uint64_t leaves = 1;
  for (int i = 0; i < remaining_deals; ++i) {
    const std::uint64_t factor =
        static_cast<std::uint64_t>(remaining_cards - i);
    if (factor == 0) break;

    if (config_.exact_enumeration_cap > 0 &&
        leaves > config_.exact_enumeration_cap / factor) {
      return config_.exact_enumeration_cap + 1;
    }
    leaves *= factor;

    if (config_.exact_enumeration_cap > 0 &&
        leaves > config_.exact_enumeration_cap) {
      return config_.exact_enumeration_cap + 1;
    }
  }
  return leaves;
}

double FiveCardStudLBRCore::ExactCheckdownValue(
    const State& state, Player lbr_player) const {
  if (state.IsTerminal()) {
    return state.PlayerReturn(lbr_player);
  }

  if (state.IsChanceNode()) {
    double value = 0.0;
    double prob_sum = 0.0;
    for (const auto& [action, prob] : state.ChanceOutcomes()) {
      SPIEL_CHECK_PROB_TOLERANCE(prob, ProbabilityDefaultTolerance());
      value += prob * ExactCheckdownValue(*state.Child(action), lbr_player);
      prob_sum += prob;
    }
    SPIEL_CHECK_FLOAT_EQ(prob_sum, 1.0);
    return value;
  }

  // In this fixed-limit game action 1 is CHECK when nothing is owed and CALL
  // when facing a bet.
  SPIEL_CHECK_TRUE(IsLegal(state, ActionType::kCall));
  return ExactCheckdownValue(
      *state.Child(ActionType::kCall), lbr_player);
}

Action FiveCardStudLBRCore::SampleChanceAction(
    const State& state, std::mt19937_64* rng) const {
  SPIEL_CHECK_TRUE(state.IsChanceNode());
  const auto outcomes = state.ChanceOutcomes();
  SPIEL_CHECK_FALSE(outcomes.empty());

  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u = uniform(*rng);

  double cumulative = 0.0;
  for (const auto& [action, prob] : outcomes) {
    cumulative += prob;
    if (u <= cumulative) return action;
  }

  // Protect against the last few ulps of floating-point accumulation.
  return outcomes.back().first;
}

double FiveCardStudLBRCore::SampledCheckdownValue(
    const State& state, Player lbr_player,
    std::uint64_t seed) const {
  std::mt19937_64 rng(seed);
  double sum = 0.0;

  for (int sample = 0; sample < config_.rollout_samples; ++sample) {
    std::unique_ptr<State> sim = state.Clone();

    while (!sim->IsTerminal()) {
      if (sim->IsChanceNode()) {
        sim->ApplyAction(SampleChanceAction(*sim, &rng));
      } else {
        SPIEL_CHECK_TRUE(IsLegal(*sim, ActionType::kCall));
        sim->ApplyAction(ActionType::kCall);
      }
    }
    sum += sim->PlayerReturn(lbr_player);
  }

  return sum / static_cast<double>(config_.rollout_samples);
}

double FiveCardStudLBRCore::CheckdownValue(
    const State& state, Player lbr_player,
    std::uint64_t seed) const {
  if (state.IsTerminal()) return state.PlayerReturn(lbr_player);

  const std::uint64_t leaves = FutureChanceLeafCount(state);
  if (config_.exact_enumeration_cap > 0 &&
      leaves <= config_.exact_enumeration_cap) {
    return ExactCheckdownValue(state, lbr_player);
  }
  return SampledCheckdownValue(state, lbr_player, seed);
}

std::uint64_t FiveCardStudLBRCore::MixSeed(std::uint64_t x) {
  // SplitMix64 finalizer: deterministic, fast and adequate for deriving
  // independent rollout streams from a user seed and a hidden-card id.
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

ActionEvaluation FiveCardStudLBRCore::EvaluateActions(
    const State& state, Player lbr_player,
    const std::vector<double>& range,
    const std::vector<int>& hidden_cards_after_raise,
    const std::vector<std::vector<double>>&
        action_probabilities_after_raise,
    std::uint64_t rollout_seed) const {
  ValidateState(state, lbr_player);
  SPIEL_CHECK_EQ(state.CurrentPlayer(), lbr_player);
  SPIEL_CHECK_FALSE(state.IsTerminal());
  SPIEL_CHECK_FALSE(state.IsChanceNode());

  const auto normalized =
      MaskAndNormalizeRange(state, lbr_player, range);
  const auto candidates =
      CandidateHiddenCards(state, lbr_player, normalized);

  ActionEvaluation result;
  result.action_values.assign(state.GetGame()->NumDistinctActions(), kNegInf);
  result.legal_actions = state.LegalActions();
  result.num_candidate_hands = candidates.size();

  const auto& stud = down_cast<const FiveCardStudState&>(state);
  const bool force_check_call =
      stud.betting_round() < config_.start_round;

  // FOLD: exact terminal utility. It does not depend on the opponent hidden
  // card because no showdown occurs.
  if (!force_check_call && IsLegal(state, ActionType::kFold)) {
    result.action_values[ActionType::kFold] =
        state.Child(ActionType::kFold)->PlayerReturn(lbr_player);
  }

  // CHECK/CALL: range-weighted check-down value.
  if (IsLegal(state, ActionType::kCall)) {
    double value = 0.0;
    for (int hidden : candidates) {
      std::unique_ptr<State> cf =
          RebuildWithOpponentHidden(state, lbr_player, hidden);
      SPIEL_CHECK_TRUE(IsLegal(*cf, ActionType::kCall));

      std::unique_ptr<State> after_call =
          cf->Child(ActionType::kCall);

      // Use the same card-specific rollout stream for CALL and the non-fold
      // continuation after RAISE. This provides common random numbers and
      // reduces local action-comparison noise.
      const std::uint64_t seed =
          MixSeed(rollout_seed ^ static_cast<std::uint64_t>(hidden + 1));
      const double v =
          CheckdownValue(*after_call, lbr_player, seed);
      value += normalized[hidden] * v;
    }
    result.action_values[ActionType::kCall] = value;
  }

  if (force_check_call) {
    SPIEL_CHECK_TRUE(IsLegal(state, ActionType::kCall));
    result.best_action = ActionType::kCall;
    return result;
  }

  // BET/RAISE: immediate fold probability from the evaluated policy, and a
  // check/call-to-showdown heuristic after non-fold, matching one-step LBR.
  if (IsLegal(state, ActionType::kRaise)) {
    SPIEL_CHECK_EQ(hidden_cards_after_raise.size(),
                   action_probabilities_after_raise.size());

    std::array<double, kDeckSize> fold_prob_by_card{};
    std::array<bool, kDeckSize> have_prob{};
    fold_prob_by_card.fill(0.0);
    have_prob.fill(false);

    for (int row = 0; row < hidden_cards_after_raise.size(); ++row) {
      const int hidden = hidden_cards_after_raise[row];
      SPIEL_CHECK_GE(hidden, 0);
      SPIEL_CHECK_LT(hidden, kDeckSize);
      SPIEL_CHECK_GT(action_probabilities_after_raise[row].size(),
                     ActionType::kFold);
      fold_prob_by_card[hidden] =
          ClampProbability(
              action_probabilities_after_raise[row][ActionType::kFold]);
      have_prob[hidden] = true;
    }

    double value = 0.0;
    for (int hidden : candidates) {
      if (!have_prob[hidden]) {
        SpielFatalError(absl::StrCat(
            "Missing opponent policy row for feasible hidden card ",
            hidden, " while evaluating LBR raise."));
      }

      std::unique_ptr<State> cf =
          RebuildWithOpponentHidden(state, lbr_player, hidden);
      std::unique_ptr<State> raised =
          cf->Child(ActionType::kRaise);

      double p_fold = fold_prob_by_card[hidden];

      // In a normal fixed-limit response to a bet/raise, fold must be legal.
      // If a future game-rule change makes it illegal, force its probability
      // to zero rather than evaluating an impossible branch.
      double fold_return = 0.0;
      if (IsLegal(*raised, ActionType::kFold)) {
        fold_return =
            raised->Child(ActionType::kFold)->PlayerReturn(lbr_player);
      } else {
        p_fold = 0.0;
      }

      // LBR's local heuristic groups all non-fold responses together and
      // assumes the opponent calls, followed by check/call to showdown.
      SPIEL_CHECK_TRUE(IsLegal(*raised, ActionType::kCall));
      std::unique_ptr<State> continued =
          raised->Child(ActionType::kCall);

      const std::uint64_t seed =
          MixSeed(rollout_seed ^ static_cast<std::uint64_t>(hidden + 1));
      const double continue_return =
          CheckdownValue(*continued, lbr_player, seed);

      const double local_value =
          p_fold * fold_return +
          (1.0 - p_fold) * continue_return;

      value += normalized[hidden] * local_value;
    }

    result.action_values[ActionType::kRaise] = value;
  }

  // Deterministic tie breaking by ascending action id.
  double best_value = kNegInf;
  for (Action action : result.legal_actions) {
    const double value = result.action_values[action];
    if (value > best_value) {
      best_value = value;
      result.best_action = action;
    }
  }

  if (result.best_action == kInvalidAction) {
    SpielFatalError("LBR failed to select a legal action.");
  }
  return result;
}

}  // namespace lbr
}  // namespace five_card_stud
}  // namespace open_spiel
