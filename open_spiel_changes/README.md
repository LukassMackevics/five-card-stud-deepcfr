# OpenSpiel changes made for this thesis

This directory is a **review/audit view** of the thesis-specific changes to
OpenSpiel. It is intentionally separate from the runnable source tree.

## Important rule

- `../open_spiel/` is the **runtime source of truth**. It is the complete
  modified OpenSpiel tree that is compiled and imported by the project.
- `added_files/` and `patches/` exist to make authorship and modifications easy
  to inspect. They are **not** imported or compiled directly.

The upstream base is Google DeepMind OpenSpiel commit:

```text
82810f6cf487a584867e592e33762bc644f2c550
```

## 1. Files added by this thesis

`added_files/` mirrors the destination paths inside `open_spiel/` and contains
only files that did not exist in the upstream base.

```text
added_files/
└── open_spiel/
    ├── games/five_card_stud/
    │   ├── five_card_stud.h
    │   ├── five_card_stud.cc
    │   ├── five_card_stud_test.cc
    │   ├── five_card_stud_lbr.h
    │   ├── five_card_stud_lbr.cc
    │   └── five_card_stud_lbr_test.cc
    └── python/
        ├── algorithms/
        │   └── five_card_stud_lbr.py
        └── pybind11/
            ├── games_five_card_stud_lbr.h
            └── games_five_card_stud_lbr.cc
```

These are exact copies of the corresponding runtime files under
`../open_spiel/open_spiel/...`.

## 2. Existing upstream files modified by this thesis

These files already existed in OpenSpiel and therefore are **not** duplicated
under `added_files/`. Their changes are shown as unified Git patches:

### `patches/001_openspiel_integration.patch`

Integrates Five-Card Stud and its LBR binding into existing OpenSpiel build and
registration files:

- `open_spiel/games/CMakeLists.txt`
- `open_spiel/python/CMakeLists.txt`
- `open_spiel/python/pybind11/pyspiel.cc`
- `open_spiel/python/tests/pyspiel_test.py`

### `patches/002_deep_cfr_modifications.patch`

Shows the modifications to the existing PyTorch DeepCFR implementation and its
test:

- `open_spiel/python/pytorch/deep_cfr.py`
- `open_spiel/python/pytorch/deep_cfr_pytorch_test.py`

The actual modified `deep_cfr.py` used by the project is located at:

```text
../open_spiel/open_spiel/python/pytorch/deep_cfr.py
```

## Why keep both `open_spiel/` and `open_spiel_changes/`?

The two directories have different purposes:

- `open_spiel/` makes the project immediately buildable and reproducible.
- `open_spiel_changes/` makes it obvious which code was newly created and which
  upstream files were modified.

This avoids presenting the complete OpenSpiel framework as thesis-authored
code while still keeping one self-contained repository.
