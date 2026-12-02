from __future__ import annotations

"""Verify the custom OpenSpiel build, modified DeepCFR and frozen model."""

import hashlib
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_SHA256 = "7fdbd0750d2db6d7331be49d85a365201086c209da4830b1771476b048953511"
MODEL = ROOT / "models" / "deepcfr_final" / "final_policy.pt"
GAME = "five_card_stud(players=2,ante=1,first_bet=2,second_bet=4,starting_stack=100,max_raises=3)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"[VERIFY] FAILED: {message}")


def main() -> None:
    try:
        import pyspiel
    except Exception as exc:
        fail(f"cannot import pyspiel: {exc}")

    try:
        from open_spiel.python.pytorch import deep_cfr
    except Exception as exc:
        fail(f"cannot import modified OpenSpiel DeepCFR: {exc}")

    # Reject accidental imports from an older ~/open_spiel checkout or
    # another environment.
    pyspiel_path = Path(pyspiel.__file__).resolve()
    deep_cfr_path = Path(deep_cfr.__file__).resolve()
    project_openspiel = (ROOT / "open_spiel").resolve()

    if project_openspiel not in pyspiel_path.parents:
        fail(f"pyspiel loaded from outside this repository: {pyspiel_path}")

    if project_openspiel not in deep_cfr_path.parents:
        fail(f"deep_cfr loaded from outside this repository: {deep_cfr_path}")

    try:
        game = pyspiel.load_game(GAME)
    except Exception as exc:
        fail(f"cannot load custom five_card_stud game: {exc}")

    if game.num_players() != 2:
        fail(f"unexpected player count: {game.num_players()}")
    if game.num_distinct_actions() != 3:
        fail(f"unexpected action count: {game.num_distinct_actions()}")
    if game.max_chance_outcomes() != 24:
        fail(f"unexpected max chance outcomes: {game.max_chance_outcomes()}")
    if list(game.information_state_tensor_shape()) != [291]:
        fail(f"unexpected information-state shape: {game.information_state_tensor_shape()}")
    if list(game.observation_tensor_shape()) != [231]:
        fail(f"unexpected observation shape: {game.observation_tensor_shape()}")

    required_symbols = [
        "DeepCFRSolver",
        "MLP",
        "ReservoirBuffer",
        "AdvantageMemory",
        "StrategyMemory",
        "_slice_buffer_experience",
    ]
    missing = [name for name in required_symbols if not hasattr(deep_cfr, name)]
    if missing:
        fail("modified deep_cfr.py is missing: " + ", ".join(missing))

    solver_params = inspect.signature(deep_cfr.DeepCFRSolver.__init__).parameters
    for name in ["traversal_workers", "mp_context", "game_name", "game_params"]:
        if name not in solver_params:
            fail(f"DeepCFRSolver missing custom parameter: {name}")

    if not MODEL.exists():
        fail(f"frozen model not found: {MODEL}")
    actual_hash = sha256(MODEL)
    if actual_hash != EXPECTED_MODEL_SHA256:
        fail(f"model SHA-256 mismatch: {actual_hash}")

    try:
        from agents.deepcfr import DeepCFRAgent
        agent = DeepCFRAgent(MODEL, device="cpu")
        state = game.new_initial_state()
        while state.is_chance_node():
            state.apply_action(int(state.chance_outcomes()[0][0]))
        player = int(state.current_player())
        output = agent.action_probabilities(state, player, decision_seed=123)
        legal = {int(a) for a in state.legal_actions()}
        if set(output.probs) != legal:
            fail(f"blueprint policy keys {set(output.probs)} != legal actions {legal}")
        if abs(sum(output.probs.values()) - 1.0) > 1e-8:
            fail(f"blueprint policy does not sum to one: {output.probs}")
    except SystemExit:
        raise
    except Exception as exc:
        fail(f"blueprint inference check failed: {exc}")

    print(f"[VERIFY] pyspiel import: OK ({pyspiel_path})")
    print(f"[VERIFY] deep_cfr source: OK ({deep_cfr_path})")
    print("[VERIFY] five_card_stud game: OK")
    print("[VERIFY] tensor shapes: 291 / 231")
    print("[VERIFY] modified DeepCFR API: OK")
    print("[VERIFY] frozen model SHA-256: OK")
    print("[VERIFY] blueprint inference: OK")
    print("ENVIRONMENT VERIFIED")


if __name__ == "__main__":
    main()
