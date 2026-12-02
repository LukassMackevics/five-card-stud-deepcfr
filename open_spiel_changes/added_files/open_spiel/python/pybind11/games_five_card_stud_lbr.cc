// Copyright 2026

#include "open_spiel/python/pybind11/games_five_card_stud_lbr.h"

#include <vector>

#include "open_spiel/games/five_card_stud/five_card_stud_lbr.h"
#include "open_spiel/python/pybind11/pybind11.h"
#include "open_spiel/spiel.h"
#include "pybind11/include/pybind11/numpy.h"
#include "pybind11/include/pybind11/stl.h"

namespace open_spiel {
namespace {

namespace py = ::pybind11;
using five_card_stud::lbr::ActionEvaluation;
using five_card_stud::lbr::FiveCardStudLBRCore;
using five_card_stud::lbr::LBRConfig;
using five_card_stud::lbr::PolicyQueryBatch;
using five_card_stud::lbr::RangeUpdateResult;

std::vector<std::vector<double>> NumpyToMatrix(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& array) {
  py::buffer_info info = array.request();
  if (info.ndim != 2) {
    throw py::value_error("action_probabilities must be a 2-D float array");
  }

  const auto rows = static_cast<std::size_t>(info.shape[0]);
  const auto cols = static_cast<std::size_t>(info.shape[1]);
  const double* data = static_cast<const double*>(info.ptr);

  std::vector<std::vector<double>> out(
      rows, std::vector<double>(cols, 0.0));
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      out[r][c] = data[r * cols + c];
    }
  }
  return out;
}

}  // namespace

void init_pyspiel_games_five_card_stud_lbr(py::module& m) {
  py::module_ sub = m.def_submodule(
      "five_card_stud_lbr",
      "C++ Local Best Response helpers for the custom Five-Card Stud game.");

  py::class_<LBRConfig>(sub, "Config")
      .def(py::init<>())
      .def_readwrite("rollout_samples", &LBRConfig::rollout_samples)
      .def_readwrite("exact_enumeration_cap",
                     &LBRConfig::exact_enumeration_cap)
      .def_readwrite("start_round", &LBRConfig::start_round)
      .def_readwrite("range_epsilon", &LBRConfig::range_epsilon);

  py::class_<PolicyQueryBatch>(sub, "PolicyQueryBatch")
      .def_readonly("hidden_cards", &PolicyQueryBatch::hidden_cards)
      .def_readonly("information_state_tensors",
                    &PolicyQueryBatch::information_state_tensors)
      .def_readonly("legal_actions", &PolicyQueryBatch::legal_actions);

  py::class_<RangeUpdateResult>(sub, "RangeUpdateResult")
      .def_readonly("range", &RangeUpdateResult::range)
      .def_readonly("evidence_probability",
                    &RangeUpdateResult::evidence_probability)
      .def_readonly("used_fallback", &RangeUpdateResult::used_fallback);

  py::class_<ActionEvaluation>(sub, "ActionEvaluation")
      .def_readonly("best_action", &ActionEvaluation::best_action)
      .def_readonly("action_values", &ActionEvaluation::action_values)
      .def_readonly("legal_actions", &ActionEvaluation::legal_actions)
      .def_readonly("num_candidate_hands",
                    &ActionEvaluation::num_candidate_hands);

  py::class_<FiveCardStudLBRCore>(sub, "Core")
      .def(py::init<const LBRConfig&>(), py::arg("config") = LBRConfig())
      .def("initial_range", &FiveCardStudLBRCore::InitialRange,
           py::arg("state"), py::arg("lbr_player"))
      .def("mask_and_normalize_range",
           &FiveCardStudLBRCore::MaskAndNormalizeRange,
           py::arg("state"), py::arg("lbr_player"), py::arg("range"))
      .def("opponent_policy_query",
           &FiveCardStudLBRCore::BuildOpponentPolicyQuery,
           py::arg("state"), py::arg("lbr_player"), py::arg("range"))
      .def("opponent_policy_query_after_lbr_action",
           &FiveCardStudLBRCore::BuildOpponentPolicyQueryAfterLBRAction,
           py::arg("state"), py::arg("lbr_player"),
           py::arg("lbr_action"), py::arg("range"))
      .def(
          "bayes_update",
          [](const FiveCardStudLBRCore& core, const State& state,
             Player lbr_player, const std::vector<double>& range,
             const std::vector<int>& hidden_cards,
             const py::array_t<double,
                               py::array::c_style | py::array::forcecast>&
                 action_probabilities,
             Action observed_action) {
            return core.BayesUpdate(
                state, lbr_player, range, hidden_cards,
                NumpyToMatrix(action_probabilities), observed_action);
          },
          py::arg("state"), py::arg("lbr_player"), py::arg("range"),
          py::arg("hidden_cards"), py::arg("action_probabilities"),
          py::arg("observed_action"))
      .def("should_consider_raise",
           &FiveCardStudLBRCore::ShouldConsiderRaise,
           py::arg("state"), py::arg("lbr_player"))
      .def(
          "evaluate_actions",
          [](const FiveCardStudLBRCore& core, const State& state,
             Player lbr_player, const std::vector<double>& range,
             const std::vector<int>& hidden_cards_after_raise,
             const py::array_t<double,
                               py::array::c_style | py::array::forcecast>&
                 action_probabilities_after_raise,
             std::uint64_t rollout_seed) {
            auto matrix = NumpyToMatrix(action_probabilities_after_raise);
            py::gil_scoped_release release;
            return core.EvaluateActions(
                state, lbr_player, range, hidden_cards_after_raise,
                matrix, rollout_seed);
          },
          py::arg("state"), py::arg("lbr_player"), py::arg("range"),
          py::arg("hidden_cards_after_raise"),
          py::arg("action_probabilities_after_raise"),
          py::arg("rollout_seed"));
}

}  // namespace open_spiel
