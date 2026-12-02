# Frozen DeepCFR model

This folder contains the inference-ready final policy and compact evidence from
the 72-hour training run.

Tracked:

```text
final_policy.pt          inference-ready average-policy network
model_manifest.json      clean model metadata + SHA-256
training_config.json     final training/evaluation configuration
training_summary.json    normalized final training summary
train_metrics.csv        training-curve data
lbr_curve.csv            final LBR checkpoint-evaluation curve
lbr/                     final 72h LBR result summary
plots/                   final training/LBR plots
```

Not tracked:

- multi-GB rotating recovery reservoirs;
- temporary crash-resume state;
- redundant intermediate network checkpoints.

Those files are not required for final model inference or official thesis
evaluation.

The final LBR configuration uses **1000 hands/seat**, **4096 Monte Carlo samples
in R1**, **exact enumeration in R2-R4** (`exact_cap=100000`), and
`start_round=0` for every evaluated checkpoint.

The LBR values are **lower-bound exploitability diagnostics**, not exact
exploitability.
