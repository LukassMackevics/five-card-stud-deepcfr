# Evaluation

Evaluation uses OpenSpiel as the game engine. The experiments assess DeepCFR and Hybrid DeepCFR against seven fixed opponents using paired, seat-swapped deals.

## Main files

```text
match_runner.py          Paired deal execution and game logging
run_blueprint.py         DeepCFR evaluation against seven opponents
run_final_comparison.py  Paired DeepCFR vs Hybrid comparison
behavior_analysis.py     Action frequencies and equity-based analysis
statistics.py            Statistical tests and confidence intervals
reporting.py             Experiment summaries and CSV reports
smoke_test.py            Integration tests
```

## Opponents

Seven fixed opponents are implemented in `agents/opponents.py`:

- Random
- SimpleRuleBased
- Rock
- TAG
- LAG
- CallingStation
- Maniac

These agents use predefined strategies and are not trained models. Their behavior remains unchanged during the official experiments.

## Evaluation protocol

Each card deal is played twice with the player positions swapped. This reduces variance caused by card distribution and seat position.

The DeepCFR and Hybrid comparison uses the same paired deals for both candidates. Action sampling is deterministic for fixed seeds and decision identifiers.

Both official experiments use seed `20261217`. Therefore, the final comparison is paired and should not be described as an independent held-out dataset.

## Reproducibility

Each experiment creates a `RUN_LOCK.json` containing the model checksum, configuration, random seed and hashes of critical source files.

The `--resume` option requires these values to remain unchanged.

## Running evaluations

```bash
bash scripts/run_blueprint.sh
bash scripts/run_final_comparison.sh
bash scripts/analyze_blueprint_behavior.sh
```

Experiment outputs are stored in the `results/` directory.