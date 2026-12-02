# Human-vs-agent GUI

The Pygame GUI is only a presentation/input layer. It never owns poker rules.

```text
human click / agent policy
        ↓
FiveCardStudState.apply_action()
        ↓
OpenSpiel updates the state
        ↓
GUI redraws the resulting state
```

Run against the frozen blueprint:

```bash
bash scripts/run_gui.sh --agent deepcfr
```

Run against the Hybrid agent:

```bash
bash scripts/run_gui.sh --agent hybrid
```

Random sanity check:

```bash
bash scripts/run_gui.sh --agent random
```

Use `--seed <integer>` to reproduce one GUI session exactly.
