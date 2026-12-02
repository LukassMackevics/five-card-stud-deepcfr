// Copyright 2026

#include "open_spiel/games/five_card_stud/five_card_stud_lbr.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace five_card_stud {
namespace lbr {
namespace {

void TestInitialRangeAndPolicyQueries() {
  std::shared_ptr<const Game> game = LoadGame(
      "five_card_stud("
      "players=2,ante=1,first_bet=2,second_bet=4,"
      "starting_stack=100,max_raises=3)");

  std::unique_ptr<State> state = game->NewInitialState();

  // P0 hidden=0, P1 hidden=1, P0 door=5 (high rank),
  // P1 door=6 (rank 0). P1 posts the bring-in, so P0 acts first.
  for (Action a : {0, 1, 5, 6}) {
    SPIEL_CHECK_TRUE(state->IsChanceNode());
    const auto legal = state->LegalActions();
    SPIEL_CHECK_TRUE(
        std::find(legal.begin(), legal.end(), a) != legal.end());
    state->ApplyAction(a);
  }

  SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);

  LBRConfig cfg;
  cfg.rollout_samples = 8;
  cfg.exact_enumeration_cap = 1000;
  FiveCardStudLBRCore core(cfg);

  auto range = core.InitialRange(*state, 0);
  SPIEL_CHECK_EQ(range.size(), kDeckSize);

  const double sum = std::accumulate(range.begin(), range.end(), 0.0);
  SPIEL_CHECK_TRUE(std::abs(sum - 1.0) < 1e-12);

  int positive = 0;
  for (double p : range) {
    if (p > 0) ++positive;
  }
  // LBR knows 3 cards: its own hidden+door and opponent door.
  SPIEL_CHECK_EQ(positive, 21);

  SPIEL_CHECK_TRUE(core.ShouldConsiderRaise(*state, 0));
  auto after_raise = core.BuildOpponentPolicyQueryAfterLBRAction(
      *state, 0, ActionType::kRaise, range);
  SPIEL_CHECK_EQ(after_raise.hidden_cards.size(), 21);
  SPIEL_CHECK_EQ(after_raise.information_state_tensors.size(), 21);

  std::vector<std::vector<double>> probs(
      after_raise.hidden_cards.size(),
      std::vector<double>(3, 1.0 / 3.0));

  auto evaluation = core.EvaluateActions(
      *state, 0, range, after_raise.hidden_cards, probs, 12345);
  SPIEL_CHECK_TRUE(
      std::find(evaluation.legal_actions.begin(),
                evaluation.legal_actions.end(),
                evaluation.best_action) != evaluation.legal_actions.end());
  SPIEL_CHECK_EQ(evaluation.action_values.size(), 3);

  // Move to an opponent decision node and verify a uniform-likelihood Bayes
  // update leaves the belief unchanged.
  std::unique_ptr<State> opp_state = state->Child(ActionType::kRaise);
  SPIEL_CHECK_EQ(opp_state->CurrentPlayer(), 1);

  auto query = core.BuildOpponentPolicyQuery(*opp_state, 0, range);
  std::vector<std::vector<double>> uniform_probs(
      query.hidden_cards.size(), std::vector<double>(3, 1.0 / 3.0));

  auto updated = core.BayesUpdate(
      *opp_state, 0, range, query.hidden_cards,
      uniform_probs, ActionType::kCall);
  SPIEL_CHECK_FALSE(updated.used_fallback);

  auto masked = core.MaskAndNormalizeRange(*opp_state, 0, range);
  for (int c = 0; c < kDeckSize; ++c) {
    SPIEL_CHECK_TRUE(std::abs(masked[c] - updated.range[c]) < 1e-12);
  }

  // Make one hidden card much more likely to CALL. Its posterior must increase.
  std::vector<std::vector<double>> informative(
      query.hidden_cards.size(), std::vector<double>(3, 0.0));
  for (int r = 0; r < query.hidden_cards.size(); ++r) {
    informative[r][ActionType::kCall] = (r == 0 ? 0.9 : 0.1);
  }
  auto updated2 = core.BayesUpdate(
      *opp_state, 0, range, query.hidden_cards,
      informative, ActionType::kCall);

  const int favored = query.hidden_cards[0];
  SPIEL_CHECK_GT(updated2.range[favored], masked[favored]);
}

}  // namespace

void RunTests() {
  TestInitialRangeAndPolicyQueries();
}

}  // namespace lbr
}  // namespace five_card_stud
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::five_card_stud::lbr::RunTests();
  std::cout << "five_card_stud_lbr_test: PASS" << std::endl;
  return 0;
}
