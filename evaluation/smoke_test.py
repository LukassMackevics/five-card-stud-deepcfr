from __future__ import annotations

"""Fast integration test for game loading, model inference, baselines and pairing."""

import argparse
import random
from pathlib import Path

import pyspiel

from agents.common import choose_with_uniform
from agents.deepcfr import DeepCFRAgent
from agents.opponents import PRIMARY_OPPONENTS, build_opponent
from evaluation import DEFAULT_GAME
from evaluation.match_runner import generate_deal, run_paired_deal, swap_deal_seats, validate_paired_deal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "models" / "deepcfr_final" / "final_policy.pt"


def first_player_state(game):
    state = game.new_initial_state()
    while state.is_chance_node():
        action = int(state.chance_outcomes()[0][0])
        state.apply_action(action)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    game = pyspiel.load_game(DEFAULT_GAME)
    blueprint = DeepCFRAgent(args.model, device=args.device)

    # Paired-deal invariant.
    rng = random.Random(12345)
    for _ in range(100):
        original = generate_deal(rng)
        validate_paired_deal(original, swap_deal_seats(original))
    print("[SMOKE] paired-deal card preservation: OK")

    # Every frozen opponent must return a legal normalized policy.
    state = first_player_state(game)
    player = int(state.current_player())
    legal = [int(a) for a in state.legal_actions()]
    for name in PRIMARY_OPPONENTS:
        agent = build_opponent(name, monte_carlo_samples=32)
        out = agent.action_probabilities(state, player, decision_seed=123)
        if set(out.probs) != set(legal):
            raise AssertionError(f"{name}: policy keys {out.probs} != legal {legal}")
        if abs(sum(out.probs.values()) - 1.0) > 1e-9:
            raise AssertionError(f"{name}: policy does not sum to 1: {out.probs}")
        action = choose_with_uniform(out.probs, legal, 0.37)
        if action not in legal:
            raise AssertionError(f"{name}: sampled illegal action {action}")
        print(f"[SMOKE] {name:20s} policy={out.probs}")

    # Small end-to-end paired match for every opponent.
    for index, name in enumerate(PRIMARY_OPPONENTS):
        opponent = build_opponent(name, monte_carlo_samples=32)
        deal = generate_deal(random.Random(1000 + index))
        pair, hands = run_paired_deal(
            game=game,
            deal=deal,
            candidate_agent=blueprint,
            opponent_agent=opponent,
            candidate_name="DeepCFR",
            opponent_name=name,
            run_index=0,
            pair_index=index,
            master_seed=999,
            decision_logger=None,
        )
        if len(hands) != 2:
            raise AssertionError("Paired match did not produce exactly two hands.")
        print(f"[SMOKE] DeepCFR vs {name:20s} pair_utility={pair.pair_mean_utility:+.3f}")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
