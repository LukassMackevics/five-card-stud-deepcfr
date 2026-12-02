#ifndef OPEN_SPIEL_GAMES_FIVE_CARD_STUD_H_
#define OPEN_SPIEL_GAMES_FIVE_CARD_STUD_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/optional.h"
#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace five_card_stud {

inline constexpr int kInvalidCard = -1;
inline constexpr int kDefaultPlayers = 2;
inline constexpr int kDefaultAnte = 1;
inline constexpr int kDefaultFirstBet = 2;
inline constexpr int kDefaultSecondBet = 4;
inline constexpr int kDefaultStartingStack = 100;
inline constexpr int kDefaultMaxRaises = 3;

inline constexpr int kNumRanks = 6;
inline constexpr int kNumSuits = 4;
inline constexpr int kDeckSize = kNumRanks * kNumSuits;
inline constexpr int kNumBettingRounds = 4;
inline constexpr int kCardsPerPlayer = 5;

class FiveCardStudGame;
class FiveCardStudObserver;

enum ActionType {
  kFold = 0,
  kCall = 1,
  kRaise = 2
};

class FiveCardStudState : public State {
 public:
  FiveCardStudState(std::shared_ptr<const Game> game, int ante, int first_bet,
                    int second_bet, int starting_stack, int max_raises);

  Player CurrentPlayer() const override;
  std::vector<Action> LegalActions() const override;
  std::string ActionToString(Player player, Action action) const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  std::vector<double> Returns() const override;

  std::string InformationStateString(Player player) const override;
  std::string ObservationString(Player player) const override;
  void InformationStateTensor(Player player,
                              absl::Span<float> values) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;

  std::unique_ptr<State> Clone() const override;
  std::vector<std::pair<Action, double>> ChanceOutcomes() const override;

  std::vector<Action> ActionsConsistentWithInformationFrom(
      Action action) const override {
    return {action};
  }

  static int CardRank(int card);
  static int CardSuit(int card);
  static std::string CardString(int card);

  // Exposed so the core hand evaluator can be tested directly.
  static uint64_t EvaluateFiveCards(const std::array<int, 5>& cards);

  int betting_round() const { return betting_round_; }
  int total_dealt() const { return total_dealt_; }
  int pot() const { return pot_; }
  int current_bet() const { return current_bet_; }
  int num_raises() const { return num_raises_; }
  int max_raises() const { return max_raises_; }

  const std::vector<std::vector<int>>& player_cards() const {
    return player_cards_;
  }
  const std::vector<std::vector<bool>>& face_up_cards() const {
    return face_up_cards_;
  }
  const std::vector<int>& round_contribution() const {
    return round_contribution_;
  }
  const std::vector<int>& total_contribution() const {
    return total_contribution_;
  }
  const std::vector<bool>& folded() const { return folded_; }

 protected:
  void DoApplyAction(Action action) override;

 private:
  friend class FiveCardStudObserver;

  void ApplyChanceDeal(Action card);
  void ApplyPlayerAction(Action action);

  void StartBettingRoundIfReady();
  void StartNextStreetOrShowdown();
  bool BettingRoundComplete() const;
  int NextPlayerFrom(Player player) const;
  void PutInChips(Player player, int amount);

  int BetSizeForCurrentRound() const;
  int StartingPlayerForRound() const;
  int LowestDoorCardPlayer() const;
  uint64_t VisibleBoardStrength(Player player) const;
  uint64_t FullHandStrength(Player player) const;
  void ResolveShowdown();

  static std::pair<Player, int> DealTargetForIndex(int total_dealt);
  static bool DealIsFaceUp(int total_dealt);

  Player cur_player_;

  int ante_;
  int first_bet_;
  int second_bet_;
  int starting_stack_;
  int max_raises_;

  int betting_round_;
  int total_dealt_;
  int current_bet_;
  int num_calls_;
  int num_raises_;
  int pot_;
  int remaining_players_;
  bool showdown_resolved_;

  std::vector<int> deck_;
  int deck_size_;

  std::vector<std::vector<int>> player_cards_;
  std::vector<std::vector<bool>> face_up_cards_;

  std::vector<double> money_;
  std::vector<int> total_contribution_;
  std::vector<int> round_contribution_;
  std::vector<bool> folded_;

  std::vector<std::vector<int>> betting_sequences_;
};

class FiveCardStudGame : public Game {
 public:
  explicit FiveCardStudGame(const GameParameters& params);

  int NumDistinctActions() const override { return 3; }
  std::unique_ptr<State> NewInitialState() const override;
  int MaxChanceOutcomes() const override { return kDeckSize; }
  int NumPlayers() const override { return 2; }

  double MinUtility() const override;
  double MaxUtility() const override;
  absl::optional<double> UtilitySum() const override { return 0; }

  std::vector<int> InformationStateTensorShape() const override;
  std::vector<int> ObservationTensorShape() const override;

  int MaxGameLength() const override;
  int MaxChanceNodesInHistory() const override { return 10; }

  std::string ActionToString(Player player, Action action) const override;

  std::shared_ptr<Observer> MakeObserver(
      absl::optional<IIGObservationType> iig_obs_type,
      const GameParameters& params) const override;

  std::shared_ptr<FiveCardStudObserver> default_observer_;
  std::shared_ptr<FiveCardStudObserver> info_state_observer_;

  int ante() const { return ante_; }
  int first_bet() const { return first_bet_; }
  int second_bet() const { return second_bet_; }
  int starting_stack() const { return starting_stack_; }
  int max_raises() const { return max_raises_; }

 private:
  int MaxTotalContributionPerPlayer() const;

  int ante_;
  int first_bet_;
  int second_bet_;
  int starting_stack_;
  int max_raises_;
};

}  // namespace five_card_stud
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_FIVE_CARD_STUD_H_
