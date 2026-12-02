# Training

The final model was produced by:

```text
train_deepcfr_72h.py
```

The script preserves the exact core parameterization used for the archived
final model. `monitor_training.py` visualizes the live metrics and
`evaluate_lbr.py` evaluates Local Best Response diagnostics.

The final trained model itself lives under `models/deepcfr_final/` so inference
and evaluation do not depend on a historical absolute `runs/...` path.

## Naming and provenance

The clean trainer writes new runs under the descriptive prefix
`deepcfr_final_72h`.  The archived `models/deepcfr_final/training_config.json`
retains the historical `run_name` (`deepcfr_3d_12hstyle`) exactly as recorded
by the original successful run.  This naming difference does not change the
model architecture or training hyperparameters.
