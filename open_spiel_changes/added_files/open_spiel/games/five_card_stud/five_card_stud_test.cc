#include "open_spiel/games/five_card_stud/five_card_stud.h"

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {
namespace five_card_stud {
namespace {

namespace testing = open_spiel::testing;

int Card(int rank, int suit) {
  SPIEL_CHECK_GE(rank, 0);
  SPIEL_CHECK_LT(rank, kNumRanks);
  SPIEL_CHECK_GE(suit, 0);
  SPIEL_CHECK_LT(suit, kNumSuits);
  return suit * kNumRanks + rank;
}

FiveCardStudState* AsStud(State* state) {
  auto* stud = dynamic_cast<FiveCardStudState*>(state);
  SPIEL_CHECK_TRUE(stud != nullptr);
  return stud;
}

const FiveCardStudState* AsStud(const State* state) {
  const auto* stud = dynamic_cast<const FiveCardStudState*>(state);
  SPIEL_CHECK_TRUE(stud != nullptr);
  return stud;
}

void Deal(State* state, int card) {
  SPIEL_CHECK_TRUE(state->IsChanceNode());
  state->ApplyAction(card);
}

void DealOpening(State* state, int p0_hidden, int p1_hidden,
                 int p0_door, int p1_door) {
  Deal(state, p0_hidden);
  Deal(state, p1_hidden);
  Deal(state, p0_door);
  Deal(state, p1_door);
}

void CheckCheck(State* state) {
  SPIEL_CHECK_FALSE(state->IsChanceNode());
  SPIEL_CHECK_FALSE(state->IsTerminal());
  state->ApplyAction(ActionType::kCall);
  state->ApplyAction(ActionType::kCall);
}

std::vector<float> InfoTensor(const State& state, Player player) {
  return state.InformationStateTensor(player);
}

std::vector<float> ObsTensor(const State& state, Player player) {
  return state.ObservationTensor(player);
}

void BasicFiveCardStudTests() {
  const auto game = LoadGame("five_card_stud");

  testing::LoadGameTest("five_card_stud");
  testing::ChanceOutcomesTest(*game);
  testing::RandomSimTest(*game, 1000);

  auto observer =
      game->MakeObserver(kDefaultObsType,
                         GameParametersFromString("single_tensor"));
  testing::RandomSimTestCustomObserver(*game, observer);
}

void GameMetadataAndShapeTest() {
  const auto game = LoadGame(
      "five_card_stud",
      {{"players", GameParameter(2)},
       {"ante", GameParameter(1)},
       {"first_bet", GameParameter(2)},
       {"second_bet", GameParameter(4)},
       {"starting_stack", GameParameter(100)},
       {"max_raises", GameParameter(3)}});

  SPIEL_CHECK_EQ(game->NumPlayers(), 2);
  SPIEL_CHECK_EQ(game->NumDistinctActions(), 3);
  SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 24);
  SPIEL_CHECK_EQ(game->MaxChanceNodesInHistory(), 10);

  // 19 player decisions + up to 10 chance events.
  SPIEL_CHECK_EQ(game->MaxGameLength(), 19);

  SPIEL_CHECK_EQ(game->InformationStateTensorShape().size(), 1);
  SPIEL_CHECK_EQ(game->InformationStateTensorShape()[0], 291);

  SPIEL_CHECK_EQ(game->ObservationTensorShape().size(), 1);
  SPIEL_CHECK_EQ(game->ObservationTensorShape()[0], 231);

  SPIEL_CHECK_EQ(game->MinUtility(), -39);
  SPIEL_CHECK_EQ(game->MaxUtility(), 39);

  // Parameter-aware dimensions should remain correct if the raise cap changes.
  const auto four_raise_game = LoadGame(
      "five_card_stud",
      {{"players", GameParameter(2)},
       {"ante", GameParameter(1)},
       {"first_bet", GameParameter(2)},
       {"second_bet", GameParameter(4)},
       {"starting_stack", GameParameter(100)},
       {"max_raises", GameParameter(4)}});

  SPIEL_CHECK_EQ(four_raise_game->InformationStateTensorShape()[0], 303);
  SPIEL_CHECK_EQ(four_raise_game->ObservationTensorShape()[0], 231);
  SPIEL_CHECK_EQ(four_raise_game->MaxGameLength(), 23);
}

void CardEncodingTest() {
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(0, 0)), "9c");
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(1, 1)), "Td");
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(2, 2)), "Jh");
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(3, 3)), "Qs");
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(4, 0)), "Kc");
  SPIEL_CHECK_EQ(FiveCardStudState::CardString(Card(5, 3)), "As");

  for (int card = 0; card < kDeckSize; ++card) {
    SPIEL_CHECK_EQ(
        card,
        Card(FiveCardStudState::CardRank(card),
             FiveCardStudState::CardSuit(card)));
  }
}

void DealAndBringInTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  // P0 door = 9c, P1 door = Td, so P0 posts the bring-in.
  DealOpening(state.get(), Card(5, 0), Card(5, 1),
              Card(0, 0), Card(1, 1));

  const auto* stud = AsStud(state.get());

  SPIEL_CHECK_EQ(stud->total_dealt(), 4);
  SPIEL_CHECK_EQ(stud->betting_round(), 0);
  SPIEL_CHECK_EQ(stud->pot(), 4);
  SPIEL_CHECK_EQ(stud->current_bet(), 2);
  SPIEL_CHECK_EQ(stud->round_contribution()[0], 2);
  SPIEL_CHECK_EQ(stud->round_contribution()[1], 0);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);

  SPIEL_CHECK_FALSE(stud->face_up_cards()[0][0]);
  SPIEL_CHECK_TRUE(stud->face_up_cards()[0][1]);
  SPIEL_CHECK_FALSE(stud->face_up_cards()[1][0]);
  SPIEL_CHECK_TRUE(stud->face_up_cards()[1][1]);

  // Equal rank uses suit only for the bring-in: clubs < diamonds.
  auto suit_tie_state = game->NewInitialState();
  DealOpening(suit_tie_state.get(), Card(5, 2), Card(5, 3),
              Card(0, 0), Card(0, 1));

  const auto* suit_tie = AsStud(suit_tie_state.get());
  SPIEL_CHECK_EQ(suit_tie->round_contribution()[0], 2);
  SPIEL_CHECK_EQ(suit_tie_state->CurrentPlayer(), 1);
}

void ChanceWithoutReplacementTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  SPIEL_CHECK_EQ(state->ChanceOutcomes().size(), 24);

  Deal(state.get(), Card(5, 0));
  SPIEL_CHECK_EQ(state->ChanceOutcomes().size(), 23);

  for (const auto& outcome : state->ChanceOutcomes()) {
    SPIEL_CHECK_NE(outcome.first, Card(5, 0));
    SPIEL_CHECK_TRUE(outcome.second > 0.0);
  }
}

void LegalActionsAndRaiseCapTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  DealOpening(state.get(), Card(5, 0), Card(5, 1),
              Card(0, 0), Card(1, 0));

  std::vector<Action> expected = {
      ActionType::kFold, ActionType::kCall, ActionType::kRaise};
  SPIEL_CHECK_TRUE(state->LegalActions() == expected);

  state->ApplyAction(ActionType::kRaise);
  state->ApplyAction(ActionType::kRaise);
  state->ApplyAction(ActionType::kRaise);

  const auto* stud = AsStud(state.get());
  SPIEL_CHECK_EQ(stud->num_raises(), 3);

  expected = {ActionType::kFold, ActionType::kCall};
  SPIEL_CHECK_TRUE(state->LegalActions() == expected);

  state->ApplyAction(ActionType::kCall);
  SPIEL_CHECK_TRUE(state->IsChanceNode());

  Deal(state.get(), Card(2, 0));
  Deal(state.get(), Card(3, 0));

  expected = {ActionType::kCall, ActionType::kRaise};
  SPIEL_CHECK_TRUE(state->LegalActions() == expected);
}

void BettingRoundTransitionTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  DealOpening(state.get(), Card(5, 0), Card(5, 1),
              Card(0, 0), Card(1, 0));

  state->ApplyAction(ActionType::kCall);
  SPIEL_CHECK_TRUE(state->IsChanceNode());

  Deal(state.get(), Card(2, 0));
  Deal(state.get(), Card(3, 0));

  CheckCheck(state.get());
  SPIEL_CHECK_TRUE(state->IsChanceNode());

  Deal(state.get(), Card(4, 0));
  Deal(state.get(), Card(0, 1));

  state->ApplyAction(ActionType::kCall);   // check
  state->ApplyAction(ActionType::kRaise);  // bet

  SPIEL_CHECK_FALSE(state->IsChanceNode());
  SPIEL_CHECK_FALSE(state->IsTerminal());

  state->ApplyAction(ActionType::kCall);
  SPIEL_CHECK_TRUE(state->IsChanceNode());
}

void FoldPayoffAndZeroSumTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  DealOpening(state.get(), Card(5, 0), Card(5, 1),
              Card(0, 0), Card(1, 0));

  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
  state->ApplyAction(ActionType::kFold);

  SPIEL_CHECK_TRUE(state->IsTerminal());
  SPIEL_CHECK_EQ(state->CurrentPlayer(), kTerminalPlayerId);

  const auto returns = state->Returns();
  SPIEL_CHECK_EQ(returns.size(), 2);
  SPIEL_CHECK_EQ(returns[0], 1.0);
  SPIEL_CHECK_EQ(returns[1], -1.0);
  SPIEL_CHECK_EQ(returns[0] + returns[1], 0.0);
}

void HandEvaluatorOrderingTest() {
  using Hand = std::array<int, 5>;

  const Hand straight_flush = {
      Card(0, 0), Card(1, 0), Card(2, 0), Card(3, 0), Card(4, 0)};
  const Hand quads = {
      Card(5, 0), Card(5, 1), Card(5, 2), Card(5, 3), Card(4, 0)};
  const Hand full_house = {
      Card(4, 0), Card(4, 1), Card(4, 2), Card(3, 0), Card(3, 1)};
  const Hand flush = {
      Card(5, 0), Card(3, 0), Card(2, 0), Card(1, 0), Card(0, 0)};
  const Hand straight = {
      Card(0, 0), Card(1, 1), Card(2, 2), Card(3, 3), Card(4, 0)};
  const Hand trips = {
      Card(3, 0), Card(3, 1), Card(3, 2), Card(5, 0), Card(4, 1)};
  const Hand two_pair = {
      Card(5, 0), Card(5, 1), Card(4, 0), Card(4, 1), Card(3, 2)};
  const Hand pair = {
      Card(5, 0), Card(5, 1), Card(4, 0), Card(3, 1), Card(2, 2)};
  const Hand high_card = {
      Card(5, 0), Card(4, 1), Card(3, 2), Card(1, 3), Card(0, 1)};

  const std::vector<Hand> strongest_to_weakest = {
      straight_flush, quads, full_house, flush, straight,
      trips, two_pair, pair, high_card};

  for (int i = 0; i + 1 < strongest_to_weakest.size(); ++i) {
    const uint64_t stronger =
        FiveCardStudState::EvaluateFiveCards(strongest_to_weakest[i]);
    const uint64_t weaker =
        FiveCardStudState::EvaluateFiveCards(strongest_to_weakest[i + 1]);
    SPIEL_CHECK_GT(stronger, weaker);
  }

  const Hand pair_aces_kqj = {
      Card(5, 0), Card(5, 1), Card(4, 0), Card(3, 1), Card(2, 2)};
  const Hand pair_aces_kqt = {
      Card(5, 0), Card(5, 1), Card(4, 0), Card(3, 1), Card(1, 2)};

  SPIEL_CHECK_GT(
      FiveCardStudState::EvaluateFiveCards(pair_aces_kqj),
      FiveCardStudState::EvaluateFiveCards(pair_aces_kqt));
}

void ShowdownAndZeroSumTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  // P0: 9c Tc Jc Qc Kc (straight flush).
  // P1: Ad Ah As Ac Kd (four of a kind).
  DealOpening(state.get(),
              Card(0, 0),
              Card(5, 1),
              Card(1, 0),
              Card(5, 2));

  state->ApplyAction(ActionType::kCall);

  Deal(state.get(), Card(2, 0));
  Deal(state.get(), Card(5, 3));
  CheckCheck(state.get());

  Deal(state.get(), Card(3, 0));
  Deal(state.get(), Card(5, 0));
  CheckCheck(state.get());

  Deal(state.get(), Card(4, 0));
  Deal(state.get(), Card(4, 1));
  CheckCheck(state.get());

  SPIEL_CHECK_TRUE(state->IsTerminal());

  const auto returns = state->Returns();
  SPIEL_CHECK_GT(returns[0], 0.0);
  SPIEL_CHECK_LT(returns[1], 0.0);
  SPIEL_CHECK_EQ(returns[0] + returns[1], 0.0);
}

void InformationPrivacyTest() {
  const auto game = LoadGame("five_card_stud");

  auto state_a = game->NewInitialState();
  auto state_b = game->NewInitialState();

  // Only P1's hidden card differs.
  DealOpening(state_a.get(),
              Card(5, 0), Card(4, 1), Card(0, 0), Card(1, 0));
  DealOpening(state_b.get(),
              Card(5, 0), Card(3, 1), Card(0, 0), Card(1, 0));

  const State& base_a = *state_a;
  const State& base_b = *state_b;

  SPIEL_CHECK_TRUE(
      InfoTensor(base_a, 0) == InfoTensor(base_b, 0));
  SPIEL_CHECK_EQ(
      state_a->InformationStateString(0),
      state_b->InformationStateString(0));

  SPIEL_CHECK_FALSE(
      InfoTensor(base_a, 1) == InfoTensor(base_b, 1));
  SPIEL_CHECK_NE(
      state_a->InformationStateString(1),
      state_b->InformationStateString(1));
}

void PerfectRecallHistoryTest() {
  const auto game = LoadGame("five_card_stud");

  auto state_a = game->NewInitialState();
  auto state_b = game->NewInitialState();

  DealOpening(state_a.get(),
              Card(5, 0), Card(5, 1), Card(0, 0), Card(1, 0));
  DealOpening(state_b.get(),
              Card(5, 0), Card(5, 1), Card(0, 0), Card(1, 0));

  // A: round 0 = 2 each.
  state_a->ApplyAction(ActionType::kCall);

  // B: round 0 = 8 each.
  state_b->ApplyAction(ActionType::kRaise);
  state_b->ApplyAction(ActionType::kRaise);
  state_b->ApplyAction(ActionType::kRaise);
  state_b->ApplyAction(ActionType::kCall);

  Deal(state_a.get(), Card(2, 0));
  Deal(state_a.get(), Card(3, 0));
  Deal(state_b.get(), Card(2, 0));
  Deal(state_b.get(), Card(3, 0));

  // A: round 1 = 6 each (check + three raises + call).
  state_a->ApplyAction(ActionType::kCall);
  state_a->ApplyAction(ActionType::kRaise);
  state_a->ApplyAction(ActionType::kRaise);
  state_a->ApplyAction(ActionType::kRaise);
  state_a->ApplyAction(ActionType::kCall);

  // B: round 1 = 0 each.
  CheckCheck(state_b.get());

  const auto* stud_a = AsStud(state_a.get());
  const auto* stud_b = AsStud(state_b.get());

  // Same current chip totals, but different historical path.
  SPIEL_CHECK_TRUE(
      stud_a->total_contribution() == stud_b->total_contribution());
  SPIEL_CHECK_EQ(stud_a->pot(), stud_b->pot());

  Deal(state_a.get(), Card(4, 0));
  Deal(state_a.get(), Card(0, 1));
  Deal(state_b.get(), Card(4, 0));
  Deal(state_b.get(), Card(0, 1));

  SPIEL_CHECK_EQ(state_a->CurrentPlayer(), state_b->CurrentPlayer());

  const State& base_a = *state_a;
  const State& base_b = *state_b;

  // Information state must remember the different public betting histories.
  SPIEL_CHECK_FALSE(
      InfoTensor(base_a, 0) == InfoTensor(base_b, 0));
  SPIEL_CHECK_NE(
      state_a->InformationStateString(0),
      state_b->InformationStateString(0));

  // A normal observation intentionally describes only the current observable
  // state, so these can be identical.
  SPIEL_CHECK_TRUE(
      ObsTensor(base_a, 0) == ObsTensor(base_b, 0));
}

void TensorFiniteAndSizeTest() {
  const auto game = LoadGame("five_card_stud");
  auto state = game->NewInitialState();

  DealOpening(state.get(), Card(5, 0), Card(5, 1),
              Card(0, 0), Card(1, 0));

  const State& base = *state;

  for (Player player = 0; player < 2; ++player) {
    const auto info = InfoTensor(base, player);
    const auto obs = ObsTensor(base, player);

    SPIEL_CHECK_EQ(info.size(), 291);
    SPIEL_CHECK_EQ(obs.size(), 231);

    for (float value : info) {
      SPIEL_CHECK_TRUE(std::isfinite(value));
    }
    for (float value : obs) {
      SPIEL_CHECK_TRUE(std::isfinite(value));
    }
  }
}

}  // namespace
}  // namespace five_card_stud
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::five_card_stud::BasicFiveCardStudTests();
  open_spiel::five_card_stud::GameMetadataAndShapeTest();
  open_spiel::five_card_stud::CardEncodingTest();
  open_spiel::five_card_stud::DealAndBringInTest();
  open_spiel::five_card_stud::ChanceWithoutReplacementTest();
  open_spiel::five_card_stud::LegalActionsAndRaiseCapTest();
  open_spiel::five_card_stud::BettingRoundTransitionTest();
  open_spiel::five_card_stud::FoldPayoffAndZeroSumTest();
  open_spiel::five_card_stud::HandEvaluatorOrderingTest();
  open_spiel::five_card_stud::ShowdownAndZeroSumTest();
  open_spiel::five_card_stud::InformationPrivacyTest();
  open_spiel::five_card_stud::PerfectRecallHistoryTest();
  open_spiel::five_card_stud::TensorFiniteAndSizeTest();
  return 0;
}
