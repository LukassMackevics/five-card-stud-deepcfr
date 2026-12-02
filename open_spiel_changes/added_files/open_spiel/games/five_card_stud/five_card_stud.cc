#include "open_spiel/games/five_card_stud/five_card_stud.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/memory/memory.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace five_card_stud {
namespace {

const GameType kGameType{
    /*short_name=*/"five_card_stud",
    /*long_name=*/"Five-Card Stud (24-card heads-up fixed-limit)",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kExplicitStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kZeroSum,
    GameType::RewardModel::kTerminal,
    /*max_num_players=*/2,
    /*min_num_players=*/2,
    /*provides_information_state_string=*/true,
    /*provides_information_state_tensor=*/true,
    /*provides_observation_string=*/true,
    /*provides_observation_tensor=*/true,
    /*parameter_specification=*/{
        {"players", GameParameter(kDefaultPlayers)},
        {"ante", GameParameter(kDefaultAnte)},
        {"first_bet", GameParameter(kDefaultFirstBet)},
        {"second_bet", GameParameter(kDefaultSecondBet)},
        {"starting_stack", GameParameter(kDefaultStartingStack)},
        {"max_raises", GameParameter(kDefaultMaxRaises)},
    }};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new FiveCardStudGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);

RegisterSingleTensorObserver single_tensor(kGameType.short_name);

std::string StatelessActionToString(Action action) {
  switch (action) {
    case ActionType::kFold:
      return "Fold";
    case ActionType::kCall:
      return "Check/Call";
    case ActionType::kRaise:
      return "Bet/Raise";
    default:
      SpielFatalError(absl::StrCat("Unknown action: ", action));
      return "";
  }
}

uint64_t EncodeKickers(const std::vector<int>& ranks_desc) {
  uint64_t out = 0;
  for (int rank : ranks_desc) {
    out = out * kNumRanks + rank;
  }
  return out;
}

}  // namespace

class FiveCardStudObserver : public Observer {
 public:
  explicit FiveCardStudObserver(IIGObservationType iig_obs_type)
      : Observer(/*has_string=*/true, /*has_tensor=*/true),
        iig_obs_type_(iig_obs_type) {}

  static void WriteObservingPlayer(int player, Allocator* allocator) {
    auto out = allocator->Get("player", {2});
    out.at(player) = 1;
  }

  static void WriteRound(const FiveCardStudState& state, Allocator* allocator) {
    auto out = allocator->Get("round", {kNumBettingRounds});
    if (state.total_dealt_ >= 4) {
      SPIEL_CHECK_GE(state.betting_round_, 0);
      SPIEL_CHECK_LT(state.betting_round_, kNumBettingRounds);
      out.at(state.betting_round_) = 1;
    }
  }

  static void WriteCurrentActor(const FiveCardStudState& state,
                                Allocator* allocator) {
    auto out = allocator->Get("current_actor", {2});
    if (!state.IsTerminal() && state.cur_player_ >= 0 &&
        state.cur_player_ < 2) {
      out.at(state.cur_player_) = 1;
    }
  }

  static void WriteCardsSinglePlayer(const FiveCardStudState& state, int player,
                                     Allocator* allocator) {
    auto own_hidden = allocator->Get("own_hidden", {kDeckSize});
    auto own_up = allocator->Get("own_up", {4, kDeckSize});
    auto opp_up = allocator->Get("opp_up", {4, kDeckSize});

    for (int slot = 0; slot < kCardsPerPlayer; ++slot) {
      const int card = state.player_cards_[player][slot];
      if (card == kInvalidCard) continue;

      if (slot == 0) {
        own_hidden.at(card) = 1;
      } else {
        own_up.at(slot - 1, card) = 1;
      }
    }

    const int opponent = 1 - player;
    for (int slot = 1; slot < kCardsPerPlayer; ++slot) {
      const int card = state.player_cards_[opponent][slot];
      if (card != kInvalidCard) {
        opp_up.at(slot - 1, card) = 1;
      }
    }
  }

  static void WriteCardsAllPlayers(const FiveCardStudState& state,
                                   Allocator* allocator) {
    auto out = allocator->Get("all_cards", {2, kCardsPerPlayer, kDeckSize});
    for (int player = 0; player < 2; ++player) {
      for (int slot = 0; slot < kCardsPerPlayer; ++slot) {
        const int card = state.player_cards_[player][slot];
        if (card != kInvalidCard) {
          out.at(player, slot, card) = 1;
        }
      }
    }
  }

  static void WriteBettingHistory(const FiveCardStudState& state,
                                  Allocator* allocator) {
    const int max_actions_per_round = state.max_raises_ + 2;
    auto out = allocator->Get(
        "betting", {kNumBettingRounds, max_actions_per_round, 3});

    for (int round = 0; round < kNumBettingRounds; ++round) {
      const auto& sequence = state.betting_sequences_[round];
      SPIEL_CHECK_LE(sequence.size(), max_actions_per_round);

      for (int i = 0; i < sequence.size(); ++i) {
        const int action = sequence[i];
        SPIEL_CHECK_GE(action, 0);
        SPIEL_CHECK_LT(action, 3);
        out.at(round, i, action) = 1;
      }
    }
  }

  static void WriteNumericPublic(const FiveCardStudState& state,
                                 Allocator* allocator) {
    auto total = allocator->Get("total_contrib", {2});
    total.at(0) = state.total_contribution_[0];
    total.at(1) = state.total_contribution_[1];

    auto round = allocator->Get("round_contrib", {2});
    round.at(0) = state.round_contribution_[0];
    round.at(1) = state.round_contribution_[1];

    auto misc = allocator->Get("misc", {3});
    misc.at(0) = state.pot_;
    misc.at(1) = state.current_bet_;
    misc.at(2) = state.num_raises_;
  }

  void WriteTensor(const State& observed_state, int player,
                   Allocator* allocator) const override {
    const auto& state =
        open_spiel::down_cast<const FiveCardStudState&>(observed_state);

    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);

    WriteObservingPlayer(player, allocator);
    WriteRound(state, allocator);
    WriteCurrentActor(state, allocator);

    if (iig_obs_type_.private_info == PrivateInfoType::kSinglePlayer) {
      WriteCardsSinglePlayer(state, player, allocator);
    } else if (iig_obs_type_.private_info == PrivateInfoType::kAllPlayers) {
      WriteCardsAllPlayers(state, allocator);
    }

    if (iig_obs_type_.public_info) {
      if (iig_obs_type_.perfect_recall) {
        WriteBettingHistory(state, allocator);
      }
      WriteNumericPublic(state, allocator);
    }
  }

  std::string StringFrom(const State& observed_state,
                         int player) const override {
    const auto& state =
        open_spiel::down_cast<const FiveCardStudState&>(observed_state);

    SPIEL_CHECK_GE(player, 0);
    SPIEL_CHECK_LT(player, 2);

    std::ostringstream ss;
    ss << "[ObsP=" << player << "]";
    ss << "[Round=" << state.betting_round_ << "]";
    ss << "[Cur=" << state.CurrentPlayer() << "]";
    ss << "[Pot=" << state.pot_ << "]";

    if (iig_obs_type_.private_info == PrivateInfoType::kSinglePlayer) {
      ss << "[Hidden="
         << FiveCardStudState::CardString(state.player_cards_[player][0])
         << "]";

      ss << "[OwnUp=";
      for (int slot = 1; slot < kCardsPerPlayer; ++slot) {
        ss << FiveCardStudState::CardString(state.player_cards_[player][slot]);
        if (slot + 1 < kCardsPerPlayer) ss << ",";
      }
      ss << "]";

      const int opponent = 1 - player;
      ss << "[OppUp=";
      for (int slot = 1; slot < kCardsPerPlayer; ++slot) {
        ss << FiveCardStudState::CardString(
            state.player_cards_[opponent][slot]);
        if (slot + 1 < kCardsPerPlayer) ss << ",";
      }
      ss << "]";
    } else if (iig_obs_type_.private_info == PrivateInfoType::kAllPlayers) {
      ss << "[AllCards=";
      for (int p = 0; p < 2; ++p) {
        ss << "P" << p << ":";
        for (int slot = 0; slot < kCardsPerPlayer; ++slot) {
          ss << FiveCardStudState::CardString(state.player_cards_[p][slot]);
          if (slot + 1 < kCardsPerPlayer) ss << ",";
        }
        if (p == 0) ss << ";";
      }
      ss << "]";
    }

    if (iig_obs_type_.public_info) {
      if (iig_obs_type_.perfect_recall) {
        ss << "[Betting=";
        for (int round = 0; round < kNumBettingRounds; ++round) {
          ss << "R" << round << ":";
          for (int action : state.betting_sequences_[round]) {
            switch (action) {
              case ActionType::kFold:
                ss << "F";
                break;
              case ActionType::kCall:
                ss << "C";
                break;
              case ActionType::kRaise:
                ss << "R";
                break;
              default:
                ss << "?";
                break;
            }
          }
          if (round + 1 < kNumBettingRounds) ss << ";";
        }
        ss << "]";
      }

      ss << "[Contrib=" << state.total_contribution_[0] << ","
         << state.total_contribution_[1] << "]";
      ss << "[RoundContrib=" << state.round_contribution_[0] << ","
         << state.round_contribution_[1] << "]";
      ss << "[Raises=" << state.num_raises_ << "]";
    }

    return ss.str();
  }

 private:
  IIGObservationType iig_obs_type_;
};

FiveCardStudState::FiveCardStudState(std::shared_ptr<const Game> game, int ante,
                                     int first_bet, int second_bet,
                                     int starting_stack, int max_raises)
    : State(game),
      cur_player_(kChancePlayerId),
      ante_(ante),
      first_bet_(first_bet),
      second_bet_(second_bet),
      starting_stack_(starting_stack),
      max_raises_(max_raises),
      betting_round_(0),
      total_dealt_(0),
      current_bet_(0),
      num_calls_(0),
      num_raises_(0),
      pot_(ante * 2),
      remaining_players_(2),
      showdown_resolved_(false),
      deck_(kDeckSize),
      deck_size_(kDeckSize),
      player_cards_(2, std::vector<int>(kCardsPerPlayer, kInvalidCard)),
      face_up_cards_(2, std::vector<bool>(kCardsPerPlayer, false)),
      money_(2, starting_stack - ante),
      total_contribution_(2, ante),
      round_contribution_(2, 0),
      folded_(2, false),
      betting_sequences_(kNumBettingRounds) {
  std::iota(deck_.begin(), deck_.end(), 0);
}

Player FiveCardStudState::CurrentPlayer() const {
  if (IsTerminal()) return kTerminalPlayerId;
  return cur_player_;
}

std::vector<Action> FiveCardStudState::LegalActions() const {
  if (IsTerminal()) return {};

  if (cur_player_ == kChancePlayerId) {
    std::vector<Action> actions;
    actions.reserve(deck_size_);
    for (int card = 0; card < kDeckSize; ++card) {
      if (deck_[card] != kInvalidCard) actions.push_back(card);
    }
    return actions;
  }

  std::vector<Action> actions;
  if (current_bet_ > round_contribution_[cur_player_]) {
    actions.push_back(ActionType::kFold);
  }
  actions.push_back(ActionType::kCall);
  if (num_raises_ < max_raises_) {
    actions.push_back(ActionType::kRaise);
  }
  return actions;
}

std::string FiveCardStudState::ActionToString(Player player,
                                              Action action) const {
  if (player == kChancePlayerId) {
    return absl::StrCat("Deal:", CardString(action));
  }

  if (action == ActionType::kCall && player >= 0 && player < 2) {
    return current_bet_ <= round_contribution_[player] ? "Check" : "Call";
  }

  if (action == ActionType::kRaise && player >= 0 && player < 2) {
    return current_bet_ == 0 ? "Bet" : "Raise";
  }

  return StatelessActionToString(action);
}

std::string FiveCardStudState::ToString() const {
  std::ostringstream ss;
  ss << "FiveCardStud24\n";
  ss << "CurrentPlayer: " << CurrentPlayer() << "\n";
  ss << "BettingRound: " << betting_round_ << "\n";
  ss << "TotalDealt: " << total_dealt_ << "\n";
  ss << "Pot: " << pot_ << "\n";
  ss << "CurrentBet: " << current_bet_ << "\n";
  ss << "Raises: " << num_raises_ << "\n";

  for (int p = 0; p < 2; ++p) {
    ss << "P" << p << " money=" << money_[p]
       << " total_contrib=" << total_contribution_[p]
       << " folded=" << folded_[p] << " cards=[";
    for (int slot = 0; slot < kCardsPerPlayer; ++slot) {
      ss << CardString(player_cards_[p][slot]);
      if (slot + 1 < kCardsPerPlayer) ss << ",";
    }
    ss << "]\n";
  }

  return ss.str();
}

bool FiveCardStudState::IsTerminal() const {
  return remaining_players_ == 1 || showdown_resolved_;
}

std::vector<double> FiveCardStudState::Returns() const {
  if (!IsTerminal()) return {0.0, 0.0};
  return {money_[0] - starting_stack_, money_[1] - starting_stack_};
}

std::string FiveCardStudState::InformationStateString(Player player) const {
  const auto& game = open_spiel::down_cast<const FiveCardStudGame&>(*game_);
  return game.info_state_observer_->StringFrom(*this, player);
}

std::string FiveCardStudState::ObservationString(Player player) const {
  const auto& game = open_spiel::down_cast<const FiveCardStudGame&>(*game_);
  return game.default_observer_->StringFrom(*this, player);
}

void FiveCardStudState::InformationStateTensor(
    Player player, absl::Span<float> values) const {
  ContiguousAllocator allocator(values);
  const auto& game = open_spiel::down_cast<const FiveCardStudGame&>(*game_);
  game.info_state_observer_->WriteTensor(*this, player, &allocator);
}

void FiveCardStudState::ObservationTensor(
    Player player, absl::Span<float> values) const {
  ContiguousAllocator allocator(values);
  const auto& game = open_spiel::down_cast<const FiveCardStudGame&>(*game_);
  game.default_observer_->WriteTensor(*this, player, &allocator);
}

std::unique_ptr<State> FiveCardStudState::Clone() const {
  return std::unique_ptr<State>(new FiveCardStudState(*this));
}

std::vector<std::pair<Action, double>>
FiveCardStudState::ChanceOutcomes() const {
  SPIEL_CHECK_EQ(cur_player_, kChancePlayerId);
  SPIEL_CHECK_GT(deck_size_, 0);

  std::vector<std::pair<Action, double>> outcomes;
  outcomes.reserve(deck_size_);
  const double probability = 1.0 / deck_size_;

  for (int card = 0; card < kDeckSize; ++card) {
    if (deck_[card] != kInvalidCard) {
      outcomes.push_back({card, probability});
    }
  }
  return outcomes;
}

void FiveCardStudState::DoApplyAction(Action action) {
  if (cur_player_ == kChancePlayerId) {
    ApplyChanceDeal(action);
  } else {
    ApplyPlayerAction(action);
  }
}

void FiveCardStudState::ApplyChanceDeal(Action card) {
  SPIEL_CHECK_GE(card, 0);
  SPIEL_CHECK_LT(card, kDeckSize);
  SPIEL_CHECK_NE(deck_[card], kInvalidCard);
  SPIEL_CHECK_LT(total_dealt_, 10);

  auto [target_player, slot] = DealTargetForIndex(total_dealt_);
  player_cards_[target_player][slot] = card;
  face_up_cards_[target_player][slot] = DealIsFaceUp(total_dealt_);

  deck_[card] = kInvalidCard;
  --deck_size_;
  ++total_dealt_;

  StartBettingRoundIfReady();
}

void FiveCardStudState::ApplyPlayerAction(Action action) {
  SPIEL_CHECK_TRUE(cur_player_ == 0 || cur_player_ == 1);
  SPIEL_CHECK_FALSE(IsTerminal());

  if (action == ActionType::kFold) {
    SPIEL_CHECK_TRUE(current_bet_ > round_contribution_[cur_player_]);

    folded_[cur_player_] = true;
    --remaining_players_;
    betting_sequences_[betting_round_].push_back(action);

    const int winner = 1 - cur_player_;
    money_[winner] += pot_;
    pot_ = 0;
    showdown_resolved_ = true;
    return;
  }

  if (action == ActionType::kCall) {
    const int to_call = current_bet_ - round_contribution_[cur_player_];
    SPIEL_CHECK_GE(to_call, 0);

    PutInChips(cur_player_, to_call);
    ++num_calls_;
    betting_sequences_[betting_round_].push_back(action);

    if (BettingRoundComplete()) {
      StartNextStreetOrShowdown();
    } else {
      cur_player_ = NextPlayerFrom(cur_player_);
    }
    return;
  }

  if (action == ActionType::kRaise) {
    SPIEL_CHECK_LT(num_raises_, max_raises_);

    const int to_call = current_bet_ - round_contribution_[cur_player_];
    SPIEL_CHECK_GE(to_call, 0);
    PutInChips(cur_player_, to_call);

    const int raise_amount = BetSizeForCurrentRound();
    current_bet_ += raise_amount;
    PutInChips(cur_player_, raise_amount);

    ++num_raises_;
    num_calls_ = 0;
    betting_sequences_[betting_round_].push_back(action);
    cur_player_ = NextPlayerFrom(cur_player_);
    return;
  }

  SpielFatalError(absl::StrCat("Unknown player action: ", action));
}

void FiveCardStudState::StartBettingRoundIfReady() {
  if (total_dealt_ != 4 && total_dealt_ != 6 &&
      total_dealt_ != 8 && total_dealt_ != 10) {
    cur_player_ = kChancePlayerId;
    return;
  }

  if (total_dealt_ == 4) betting_round_ = 0;
  if (total_dealt_ == 6) betting_round_ = 1;
  if (total_dealt_ == 8) betting_round_ = 2;
  if (total_dealt_ == 10) betting_round_ = 3;

  round_contribution_[0] = 0;
  round_contribution_[1] = 0;
  current_bet_ = 0;
  num_calls_ = 0;
  num_raises_ = 0;

  if (betting_round_ == 0) {
    const Player opener = LowestDoorCardPlayer();
    current_bet_ = first_bet_;
    PutInChips(opener, first_bet_);
    cur_player_ = NextPlayerFrom(opener);
  } else {
    cur_player_ = StartingPlayerForRound();
  }
}

void FiveCardStudState::StartNextStreetOrShowdown() {
  if (total_dealt_ == 10) {
    ResolveShowdown();
  } else {
    cur_player_ = kChancePlayerId;
  }
}

bool FiveCardStudState::BettingRoundComplete() const {
  if (remaining_players_ == 1) return true;

  if (current_bet_ == 0) {
    return num_calls_ == remaining_players_;
  }
  return num_calls_ == remaining_players_ - 1;
}

int FiveCardStudState::NextPlayerFrom(Player player) const {
  for (int offset = 1; offset <= 2; ++offset) {
    const int candidate = (player + offset) % 2;
    if (!folded_[candidate]) return candidate;
  }

  SpielFatalError("No next player found.");
  return -1;
}

void FiveCardStudState::PutInChips(Player player, int amount) {
  SPIEL_CHECK_GE(amount, 0);
  SPIEL_CHECK_GE(money_[player], amount);

  pot_ += amount;
  total_contribution_[player] += amount;
  round_contribution_[player] += amount;
  money_[player] -= amount;
}

int FiveCardStudState::BetSizeForCurrentRound() const {
  return betting_round_ < 2 ? first_bet_ : second_bet_;
}

int FiveCardStudState::LowestDoorCardPlayer() const {
  const int card0 = player_cards_[0][1];
  const int card1 = player_cards_[1][1];

  SPIEL_CHECK_NE(card0, kInvalidCard);
  SPIEL_CHECK_NE(card1, kInvalidCard);

  const int rank0 = CardRank(card0);
  const int rank1 = CardRank(card1);

  if (rank0 != rank1) return rank0 < rank1 ? 0 : 1;

  const int suit0 = CardSuit(card0);
  const int suit1 = CardSuit(card1);
  return suit0 < suit1 ? 0 : 1;
}

int FiveCardStudState::StartingPlayerForRound() const {
  const uint64_t strength0 = VisibleBoardStrength(0);
  const uint64_t strength1 = VisibleBoardStrength(1);

  if (strength0 == strength1) return 0;
  return strength0 > strength1 ? 0 : 1;
}

uint64_t FiveCardStudState::VisibleBoardStrength(Player player) const {
  std::array<int, kNumRanks> rank_count{};
  std::vector<int> visible_ranks;

  for (int slot = 1; slot < kCardsPerPlayer; ++slot) {
    const int card = player_cards_[player][slot];
    if (card != kInvalidCard) {
      visible_ranks.push_back(CardRank(card));
    }
  }

  for (int rank : visible_ranks) {
    ++rank_count[rank];
  }

  std::vector<std::pair<int, int>> groups;
  for (int rank = kNumRanks - 1; rank >= 0; --rank) {
    if (rank_count[rank] > 0) {
      groups.push_back({rank_count[rank], rank});
    }
  }

  std::sort(groups.begin(), groups.end(),
            [](const auto& lhs, const auto& rhs) {
              if (lhs.first != rhs.first) return lhs.first > rhs.first;
              return lhs.second > rhs.second;
            });

  if (groups.empty()) return 0;

  int category = 0;
  if (groups[0].first == 4) {
    category = 4;
  } else if (groups[0].first == 3) {
    category = 3;
  } else if (groups[0].first == 2 && groups.size() >= 2 &&
             groups[1].first == 2) {
    category = 2;
  } else if (groups[0].first == 2) {
    category = 1;
  }

  std::vector<int> rank_order;
  for (const auto& group : groups) {
    for (int i = 0; i < group.first; ++i) {
      rank_order.push_back(group.second);
    }
  }

  return (static_cast<uint64_t>(category) << 32) |
         EncodeKickers(rank_order);
}

uint64_t FiveCardStudState::EvaluateFiveCards(
    const std::array<int, 5>& cards) {
  std::array<int, kNumRanks> rank_count{};
  std::array<int, kNumSuits> suit_count{};
  std::vector<int> ranks;
  ranks.reserve(5);

  for (int card : cards) {
    SPIEL_CHECK_GE(card, 0);
    SPIEL_CHECK_LT(card, kDeckSize);

    const int rank = CardRank(card);
    const int suit = CardSuit(card);

    ++rank_count[rank];
    ++suit_count[suit];
    ranks.push_back(rank);
  }

  std::sort(ranks.begin(), ranks.end());

  bool flush = false;
  for (int count : suit_count) {
    if (count == 5) {
      flush = true;
      break;
    }
  }

  bool straight = false;
  int straight_high = -1;
  {
    std::vector<int> unique_ranks = ranks;
    unique_ranks.erase(
        std::unique(unique_ranks.begin(), unique_ranks.end()),
        unique_ranks.end());

    if (unique_ranks.size() == 5 &&
        unique_ranks[4] - unique_ranks[0] == 4) {
      straight = true;
      straight_high = unique_ranks[4];
    }
  }

  std::vector<std::pair<int, int>> groups;
  for (int rank = kNumRanks - 1; rank >= 0; --rank) {
    if (rank_count[rank] > 0) {
      groups.push_back({rank_count[rank], rank});
    }
  }

  std::sort(groups.begin(), groups.end(),
            [](const auto& lhs, const auto& rhs) {
              if (lhs.first != rhs.first) return lhs.first > rhs.first;
              return lhs.second > rhs.second;
            });

  if (straight && flush) {
    return (static_cast<uint64_t>(8) << 32) | straight_high;
  }

  if (groups[0].first == 4) {
    return (static_cast<uint64_t>(7) << 32) |
           (static_cast<uint64_t>(groups[0].second) << 4) |
           groups[1].second;
  }

  if (groups[0].first == 3 && groups[1].first == 2) {
    return (static_cast<uint64_t>(6) << 32) |
           (static_cast<uint64_t>(groups[0].second) << 4) |
           groups[1].second;
  }

  if (flush) {
    std::vector<int> descending = ranks;
    std::sort(descending.begin(), descending.end(), std::greater<int>());
    return (static_cast<uint64_t>(5) << 32) |
           EncodeKickers(descending);
  }

  if (straight) {
    return (static_cast<uint64_t>(4) << 32) | straight_high;
  }

  if (groups[0].first == 3) {
    std::vector<int> kickers;
    for (int i = 1; i < groups.size(); ++i) {
      kickers.push_back(groups[i].second);
    }
    return (static_cast<uint64_t>(3) << 32) |
           (static_cast<uint64_t>(groups[0].second) << 8) |
           EncodeKickers(kickers);
  }

  if (groups[0].first == 2 && groups[1].first == 2) {
    const int high_pair = std::max(groups[0].second, groups[1].second);
    const int low_pair = std::min(groups[0].second, groups[1].second);
    const int kicker = groups[2].second;

    return (static_cast<uint64_t>(2) << 32) |
           (static_cast<uint64_t>(high_pair) << 8) |
           (static_cast<uint64_t>(low_pair) << 4) |
           kicker;
  }

  if (groups[0].first == 2) {
    std::vector<int> kickers;
    for (int i = 1; i < groups.size(); ++i) {
      kickers.push_back(groups[i].second);
    }

    return (static_cast<uint64_t>(1) << 32) |
           (static_cast<uint64_t>(groups[0].second) << 16) |
           EncodeKickers(kickers);
  }

  std::vector<int> descending = ranks;
  std::sort(descending.begin(), descending.end(), std::greater<int>());
  return EncodeKickers(descending);
}

uint64_t FiveCardStudState::FullHandStrength(Player player) const {
  std::array<int, 5> cards;
  for (int slot = 0; slot < kCardsPerPlayer; ++slot) {
    SPIEL_CHECK_NE(player_cards_[player][slot], kInvalidCard);
    cards[slot] = player_cards_[player][slot];
  }
  return EvaluateFiveCards(cards);
}

void FiveCardStudState::ResolveShowdown() {
  const uint64_t strength0 = FullHandStrength(0);
  const uint64_t strength1 = FullHandStrength(1);

  if (strength0 > strength1) {
    money_[0] += pot_;
  } else if (strength1 > strength0) {
    money_[1] += pot_;
  } else {
    money_[0] += pot_ / 2.0;
    money_[1] += pot_ / 2.0;
  }

  pot_ = 0;
  showdown_resolved_ = true;
}

int FiveCardStudState::CardRank(int card) {
  SPIEL_CHECK_GE(card, 0);
  SPIEL_CHECK_LT(card, kDeckSize);
  return card % kNumRanks;
}

int FiveCardStudState::CardSuit(int card) {
  SPIEL_CHECK_GE(card, 0);
  SPIEL_CHECK_LT(card, kDeckSize);
  return card / kNumRanks;
}

std::string FiveCardStudState::CardString(int card) {
  if (card == kInvalidCard) return "--";

  static const char* kRanks = "9TJQKA";
  static const char* kSuits[] = {"c", "d", "h", "s"};

  const int rank = CardRank(card);
  const int suit = CardSuit(card);
  return std::string(1, kRanks[rank]) + kSuits[suit];
}

std::pair<Player, int> FiveCardStudState::DealTargetForIndex(
    int total_dealt) {
  switch (total_dealt) {
    case 0: return {0, 0};
    case 1: return {1, 0};
    case 2: return {0, 1};
    case 3: return {1, 1};
    case 4: return {0, 2};
    case 5: return {1, 2};
    case 6: return {0, 3};
    case 7: return {1, 3};
    case 8: return {0, 4};
    case 9: return {1, 4};
    default:
      SpielFatalError("Invalid total_dealt index.");
      return {0, 0};
  }
}

bool FiveCardStudState::DealIsFaceUp(int total_dealt) {
  return total_dealt >= 2;
}

FiveCardStudGame::FiveCardStudGame(const GameParameters& params)
    : Game(kGameType, params),
      ante_(ParameterValue<int>("ante")),
      first_bet_(ParameterValue<int>("first_bet")),
      second_bet_(ParameterValue<int>("second_bet")),
      starting_stack_(ParameterValue<int>("starting_stack")),
      max_raises_(ParameterValue<int>("max_raises")) {
  SPIEL_CHECK_EQ(ParameterValue<int>("players"), 2);

  SPIEL_CHECK_GE(ante_, 0);
  SPIEL_CHECK_GT(first_bet_, 0);
  SPIEL_CHECK_GT(second_bet_, 0);
  SPIEL_CHECK_GE(second_bet_, first_bet_);
  SPIEL_CHECK_GE(max_raises_, 0);
  SPIEL_CHECK_GT(starting_stack_, 0);

  // No all-in / side-pot model is implemented, so every capped legal betting
  // sequence must be affordable.
  SPIEL_CHECK_GE(starting_stack_, MaxTotalContributionPerPlayer());

  default_observer_ =
      std::make_shared<FiveCardStudObserver>(kDefaultObsType);
  info_state_observer_ =
      std::make_shared<FiveCardStudObserver>(kInfoStateObsType);
}

std::unique_ptr<State> FiveCardStudGame::NewInitialState() const {
  return absl::make_unique<FiveCardStudState>(
      shared_from_this(), ante_, first_bet_, second_bet_, starting_stack_,
      max_raises_);
}

int FiveCardStudGame::MaxTotalContributionPerPlayer() const {
  return ante_ +
         first_bet_ * (1 + 2 * max_raises_) +
         2 * second_bet_ * max_raises_;
}

double FiveCardStudGame::MinUtility() const {
  return -MaxTotalContributionPerPlayer();
}

double FiveCardStudGame::MaxUtility() const {
  return MaxTotalContributionPerPlayer();
}

std::vector<int> FiveCardStudGame::InformationStateTensorShape() const {
  const int base_without_history =
      2 + 4 + 2 +
      kDeckSize +
      4 * kDeckSize +
      4 * kDeckSize +
      2 + 2 + 3;

  const int betting_history =
      kNumBettingRounds * (max_raises_ + 2) * 3;

  return {base_without_history + betting_history};
}

std::vector<int> FiveCardStudGame::ObservationTensorShape() const {
  return {
      2 + 4 + 2 +
      kDeckSize +
      4 * kDeckSize +
      4 * kDeckSize +
      2 + 2 + 3
  };
}

int FiveCardStudGame::MaxGameLength() const {
  // Chance events are excluded by OpenSpiel's definition.
  return 4 * max_raises_ + 7;
}

std::string FiveCardStudGame::ActionToString(Player player,
                                             Action action) const {
  if (player == kChancePlayerId) {
    return absl::StrCat("Deal:", FiveCardStudState::CardString(action));
  }
  return StatelessActionToString(action);
}

std::shared_ptr<Observer> FiveCardStudGame::MakeObserver(
    absl::optional<IIGObservationType> iig_obs_type,
    const GameParameters& params) const {
  if (params.empty()) {
    return std::make_shared<FiveCardStudObserver>(
        iig_obs_type.value_or(kDefaultObsType));
  }
  return MakeRegisteredObserver(iig_obs_type, params);
}

}  // namespace five_card_stud
}  // namespace open_spiel
