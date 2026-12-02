# OpenSpiel provenance and thesis modifications

The repository contains a vendored, modified snapshot of **Google DeepMind
OpenSpiel** under `open_spiel/`.

## Upstream base

- upstream project: `google-deepmind/open_spiel`
- upstream base commit: `82810f6cf487a584867e592e33762bc644f2c550`
- OpenSpiel version at that base: `1.6.12`
- upstream license: Apache License 2.0
- original development fork: `LukassMackevics/open_spiel_stud`

The exact base SHA is also stored in `OPEN_SPIEL_BASE_COMMIT.txt`.

## Two complementary views of the OpenSpiel code

### `open_spiel/` — runnable source of truth

This is the complete modified OpenSpiel tree used for building `pyspiel`,
training DeepCFR and running the final agents. The project's modified DeepCFR
implementation lives directly at:

```text
open_spiel/open_spiel/python/pytorch/deep_cfr.py
```

The custom Five-Card Stud implementation lives at:

```text
open_spiel/open_spiel/games/five_card_stud/
```

### `open_spiel_changes/` — authorship/change audit

This directory exists only to make thesis-specific work easy to inspect:

- `open_spiel_changes/added_files/` contains exact copies of files newly added
  to OpenSpiel by this project;
- `open_spiel_changes/patches/` contains unified diffs for upstream files that
  already existed and were modified.

The `open_spiel_changes/` copies are documentation/audit artifacts. Runtime code
must always be taken from `open_spiel/`.

## Modified upstream files

The principal existing upstream files modified by the project are:

```text
open_spiel/open_spiel/games/CMakeLists.txt
open_spiel/open_spiel/python/CMakeLists.txt
open_spiel/open_spiel/python/pybind11/pyspiel.cc
open_spiel/open_spiel/python/tests/pyspiel_test.py
open_spiel/open_spiel/python/pytorch/deep_cfr.py
open_spiel/open_spiel/python/pytorch/deep_cfr_pytorch_test.py
```

The corresponding exact diffs are stored under `open_spiel_changes/patches/`.

## Newly added files

The newly authored Five-Card Stud game/LBR files are listed and mirrored under
`open_spiel_changes/added_files/`. See `open_spiel_changes/README.md` for the
complete list.

## Why OpenSpiel is vendored

The final thesis repository vendors the modified framework instead of requiring
an external submodule or a manual patching step. This makes a downloaded ZIP
self-contained and keeps the exact modified `deep_cfr.py` next to the code that
uses it. The separate `open_spiel_changes/` view prevents the complete upstream
framework from being confused with thesis-authored code.
