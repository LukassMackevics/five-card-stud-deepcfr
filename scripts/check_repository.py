
from __future__ import annotations

"""Static repository sanity check that does not require a built pyspiel."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_SHA256 = "7fdbd0750d2db6d7331be49d85a365201086c209da4830b1771476b048953511"

ALLOWED_HISTORICAL_PATH_FILES = {
    "models/deepcfr_final/training_config.json",
    "models/deepcfr_final/lbr/final_start_round_0.json",
}

ADDED_FILE_MAP = {
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud.h":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud.h",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud.cc":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud.cc",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_test.cc":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud_test.cc",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_lbr.h":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud_lbr.h",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_lbr.cc":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud_lbr.cc",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_lbr_test.cc":
        "open_spiel_changes/added_files/open_spiel/games/five_card_stud/five_card_stud_lbr_test.cc",
    "open_spiel/open_spiel/python/algorithms/five_card_stud_lbr.py":
        "open_spiel_changes/added_files/open_spiel/python/algorithms/five_card_stud_lbr.py",
    "open_spiel/open_spiel/python/pybind11/games_five_card_stud_lbr.h":
        "open_spiel_changes/added_files/open_spiel/python/pybind11/games_five_card_stud_lbr.h",
    "open_spiel/open_spiel/python/pybind11/games_five_card_stud_lbr.cc":
        "open_spiel_changes/added_files/open_spiel/python/pybind11/games_five_card_stud_lbr.cc",
}

PATCHES = [
    "open_spiel_changes/patches/001_openspiel_integration.patch",
    "open_spiel_changes/patches/002_deep_cfr_modifications.patch",
]

REQUIRED = [
    "agents/deepcfr.py",
    "agents/hybrid.py",
    "agents/online_refinement.py",
    "agents/opponents.py",
    "configs/game.json",
    "configs/hybrid.json",
    "configs/evaluation.json",
    "evaluation/match_runner.py",
    "evaluation/run_blueprint.py",
    "evaluation/run_final_comparison.py",
    "gui/main.py",
    "models/deepcfr_final/final_policy.pt",
    "models/deepcfr_final/model_manifest.json",
    "open_spiel/LICENSE",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud.h",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud.cc",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_test.cc",
    "open_spiel/open_spiel/games/five_card_stud/five_card_stud_lbr.cc",
    "open_spiel/open_spiel/python/pytorch/deep_cfr.py",
    "open_spiel/open_spiel/python/algorithms/five_card_stud_lbr.py",
    "open_spiel/open_spiel/python/pybind11/games_five_card_stud_lbr.cc",
    "open_spiel_changes/README.md",
    *PATCHES,
    *ADDED_FILE_MAP.values(),
    "training/train_deepcfr_72h.py",
    "scripts/setup.sh",
    "scripts/verify_environment.py",
    "OPEN_SPIEL_BASE_COMMIT.txt",
    "OPEN_SPIEL_PROVENANCE.md",
]

FORBIDDEN_TOP_LEVEL = ["third_party", "open_spiel_extension"]

LOCAL_GENERATED_PREFIXES = {
    (".venv",),
    ("venv",),
    (".git",),
    ("build",),
    ("open_spiel", "build"),
    ("results",),
    ("runs",),
    ("training_runs",),
    (".pytest_cache",),
}


def is_local_generated(path: Path) -> bool:
    try:
        parts = path.relative_to(ROOT).parts
    except ValueError:
        return False

    if "__pycache__" in parts or path.suffix in {".pyc", ".pyo"}:
        return True

    return any(
        parts[:len(prefix)] == prefix
        for prefix in LOCAL_GENERATED_PREFIXES
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    errors: list[str] = []

    for rel in REQUIRED:
        if not (ROOT / rel).exists():
            errors.append(f"missing: {rel}")

    for name in FORBIDDEN_TOP_LEVEL:
        if (ROOT / name).exists():
            errors.append(f"obsolete top-level path still present: {name}/")

    model = ROOT / "models/deepcfr_final/final_policy.pt"
    if model.exists():
        actual = sha256(model)
        if actual != EXPECTED_MODEL_SHA256:
            errors.append(f"model SHA-256 mismatch: {actual}")

    for rel in [
        "configs/game.json",
        "configs/hybrid.json",
        "configs/evaluation.json",
        "models/deepcfr_final/model_manifest.json",
    ]:
        path = ROOT / rel
        if path.exists():
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"invalid JSON {rel}: {exc}")

    game_cc = ROOT / "open_spiel/open_spiel/games/five_card_stud/five_card_stud.cc"
    if game_cc.exists():
        text = game_cc.read_text(encoding="utf-8", errors="ignore")
        for token in ["REGISTER_SPIEL_GAME", "FiveCardStudObserver", "EvaluateFiveCards"]:
            if token not in text:
                errors.append(f"custom game source missing expected token: {token}")

    deep_cfr = ROOT / "open_spiel/open_spiel/python/pytorch/deep_cfr.py"
    if deep_cfr.exists():
        text = deep_cfr.read_text(encoding="utf-8", errors="ignore")
        for token in ["traversal_workers", "_slice_buffer_experience", "_worker_collect_traversals"]:
            if token not in text:
                errors.append(f"modified DeepCFR source missing expected token: {token}")

    # Verify that added OpenSpiel files match their review copies.
    for runtime_rel, mirror_rel in ADDED_FILE_MAP.items():
        runtime = ROOT / runtime_rel
        mirror = ROOT / mirror_rel
        if runtime.exists() and mirror.exists() and runtime.read_bytes() != mirror.read_bytes():
            errors.append(f"OpenSpiel added-file mirror is out of sync: {mirror_rel}")

    # Verify that patches match the current OpenSpiel modifications.
    for patch_rel in PATCHES:
        patch_path = ROOT / patch_rel
        if not patch_path.exists():
            continue
        try:
            result = subprocess.run(
                ["git", "apply", "--reverse", "--check", str(patch_path)],
                cwd=ROOT / "open_spiel",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                errors.append(
                    f"OpenSpiel patch does not match runtime source: {patch_rel}: "
                    + result.stderr.strip()
                )
        except FileNotFoundError:
            pass

    cache_hits = []
    for path in ROOT.rglob("*"):
        if is_local_generated(path):
            continue
        if path.is_file() and (path.suffix in {".pyc", ".pyo"} or "__pycache__" in path.parts):
            cache_hits.append(str(path.relative_to(ROOT)))

    if cache_hits:
        errors.append("generated Python cache files present: " + ", ".join(cache_hits[:10]))

    for path in ROOT.rglob("*"):
        if is_local_generated(path):
            continue
        if not path.is_file() or path.suffix in {".pt", ".png", ".so", ".a"}:
            continue

        rel = str(path.relative_to(ROOT))
        if rel in ALLOWED_HISTORICAL_PATH_FILES:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        personal_prefix = "/home/" + "lukass/"
        if personal_prefix in text:
            errors.append(f"personal absolute path leaked into: {rel}")

    # OpenSpiel may contain nested Git repositories for third-party dependencies.
    # Check only unexpected nested repositories outside OpenSpiel.
    nested_git = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob(".git")
        if p != ROOT / ".git"
        and not is_local_generated(p)
        and p.relative_to(ROOT).parts[0] != "open_spiel"
    ]

    if nested_git:
        errors.append(
            "unexpected nested .git metadata outside OpenSpiel: "
            + ", ".join(nested_git[:5])
        )

    if errors:
        print("REPOSITORY CHECK FAILED")
        for error in errors:
            print(" -", error)
        raise SystemExit(1)

    total_mib = sum(
        p.stat().st_size
        for p in ROOT.rglob("*")
        if p.is_file() and not is_local_generated(p)
    ) / 1024**2

    print("REPOSITORY CHECK PASSED")
    print("Model SHA-256:", EXPECTED_MODEL_SHA256)
    print(f"Repository source/artifact size: {total_mib:.2f} MiB")
    print("Runtime OpenSpiel source: open_spiel/")
    print("OpenSpiel change audit: open_spiel_changes/")


if __name__ == "__main__":
    main()
