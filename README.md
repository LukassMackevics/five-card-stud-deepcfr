# Five-Card Stud DeepCFR

Bachelor-thesis implementation of a machine-learning poker agent for a custom
heads-up fixed-limit **Five-Card Stud** game with a reduced 24-card deck.

The repository is self-contained at source-code level. The exact modified
OpenSpiel source used by the project is included under `open_spiel/`; no
submodule, separate clone or manual patch application is required.

## The most important repository distinction

There are two OpenSpiel-related directories on purpose:

```text
open_spiel/          complete runnable modified OpenSpiel source
open_spiel_changes/  clear audit of what this thesis added or changed
```

`open_spiel/` is always the **runtime source of truth**.

`open_spiel_changes/` is for readability and thesis/code review:

- `added_files/` contains only files newly created for this project;
- `patches/` shows changes to files that already existed in upstream OpenSpiel,
  including the modified PyTorch `deep_cfr.py`.

See `open_spiel_changes/README.md` and `OPEN_SPIEL_PROVENANCE.md`.

## Where is everything?

1. **Five-Card Stud rules used at runtime** → `open_spiel/open_spiel/games/five_card_stud/`
2. **Modified DeepCFR used at runtime** → `open_spiel/open_spiel/python/pytorch/deep_cfr.py`
3. **Only thesis-added OpenSpiel files** → `open_spiel_changes/added_files/`
4. **Diffs of modified upstream files** → `open_spiel_changes/patches/`
5. **Final agent inference** → `agents/`
6. **Frozen trained model** → `models/deepcfr_final/`
7. **Experiments** → `evaluation/` and `scripts/`
8. **Human-vs-agent GUI** → `gui/`

Exploratory MCCFR/MC-LCFR/lambda/factorial development experiments are not part
of this clean thesis repository.

## Final system

### DeepCFR blueprint

- model: `models/deepcfr_final/final_policy.pt`
- information-state size: `291`
- actions: Fold / Check-Call / Bet-Raise
- completed CFR iterations: `8520`
- final model SHA-256:
  `7fdbd0750d2db6d7331be49d85a365201086c209da4830b1771476b048953511`

### Hybrid DeepCFR

```text
Rounds 1-2 : DeepCFR blueprint
Round 3    : Monte Carlo action-value refinement, λ3 = 0.70
Round 4    : exact action-value enumeration using a uniform
             opponent hidden-card range, λ4 = 0.90
```

The online component is an empirical local refinement method, not safe subgame
solving and not a Nash/exploitability guarantee.

## Repository map

```text
five-card-stud-deepcfr/
├── agents/                  final DeepCFR/Hybrid agents and opponents
├── configs/                 game, Hybrid and evaluation configuration
├── evaluation/              paired-deal evaluation and statistics
├── gui/                     human-vs-agent Pygame interface
├── models/deepcfr_final/    frozen policy and compact training evidence
├── open_spiel/              full modified OpenSpiel; runtime source of truth
├── open_spiel_changes/      added-files mirror + patches of modified files
├── results/                 generated official results
├── scripts/                 setup, checks and launch commands
├── training/                final trainer, monitor and LBR evaluator
├── OPEN_SPIEL_BASE_COMMIT.txt
├── OPEN_SPIEL_PROVENANCE.md
└── README.md
```

## First-time setup in WSL/Linux

Activate the Python environment you want to use and run from the repository
root:

```bash
bash scripts/setup.sh
```

This installs dependencies, builds the **included** modified `open_spiel/` tree,
and verifies the custom game, modified DeepCFR API and frozen model.

Then run:

```bash
bash scripts/run_smoke.sh
```

A successful final line is:

```text
SMOKE TEST PASSED
```

## Common commands

```bash
bash scripts/run_gui.sh --agent deepcfr
bash scripts/run_gui.sh --agent hybrid
bash scripts/run_blueprint.sh
bash scripts/analyze_blueprint_behavior.sh
bash scripts/run_final_comparison.sh
```

The official experiments evaluate the agents against seven fixed opponents.
The blueprint evaluation and the final comparison use the same random seed
(20261217). The final comparison is paired, not an independent held-out test.

## OpenSpiel licensing/provenance

The complete `open_spiel/` tree is not thesis-authored code. It is a modified
snapshot of Google DeepMind OpenSpiel. The upstream Apache-2.0 license is
preserved at `open_spiel/LICENSE`. Thesis-specific additions and modifications
are explicitly separated in `open_spiel_changes/`.
