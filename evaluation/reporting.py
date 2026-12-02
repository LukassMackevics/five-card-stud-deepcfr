from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from agents.common import stable_u64
from evaluation.statistics import (
    cohen_dz,
    holm_adjust,
    mean_ci_bootstrap,
    sign_flip_pvalue,
    win_tie_loss,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def summarize_single_candidate(pair_rows: list[dict], *, seed: int) -> list[dict]:
    by_opponent: dict[str, list[float]] = defaultdict(list)
    by_block: dict[tuple[int, int], list[float]] = defaultdict(list)

    for row in pair_rows:
        value = float(row["pair_mean_utility"])
        by_opponent[str(row["opponent"])].append(value)
        by_block[(int(row["run"]), int(row["pair"]))].append(value)

    out: list[dict] = []
    for opponent in sorted(by_opponent):
        mean, low, high = mean_ci_bootstrap(
            by_opponent[opponent],
            seed=stable_u64(seed, "single", opponent),
        )
        out.append({
            "scope": opponent,
            "blocks": len(by_opponent[opponent]),
            "chips_per_hand": mean,
            "ci95_low": low,
            "ci95_high": high,
        })

    aggregate = [sum(values) / len(values) for values in by_block.values()]
    mean, low, high = mean_ci_bootstrap(
        aggregate,
        seed=stable_u64(seed, "single", "primary_equal_weight"),
    )
    out.append({
        "scope": "PRIMARY_EQUAL_WEIGHT",
        "blocks": len(aggregate),
        "chips_per_hand": mean,
        "ci95_low": low,
        "ci95_high": high,
    })
    return out


def summarize_final_comparison(pair_rows: list[dict], *, seed: int) -> tuple[list[dict], list[dict]]:
    # candidate -> opponent -> (run,pair) -> value
    cube: dict[str, dict[str, dict[tuple[int, int], float]]] = defaultdict(lambda: defaultdict(dict))
    for row in pair_rows:
        cube[str(row["candidate"])][str(row["opponent"])][
            (int(row["run"]), int(row["pair"]))
        ] = float(row["pair_mean_utility"])

    candidates = sorted(cube)
    if candidates != ["DeepCFR", "HybridDeepCFR"]:
        raise RuntimeError(f"Unexpected final candidates: {candidates}")

    per_candidate: list[dict] = []
    for candidate in candidates:
        all_blocks: dict[tuple[int, int], list[float]] = defaultdict(list)
        for opponent, block_map in cube[candidate].items():
            values = list(block_map.values())
            mean, low, high = mean_ci_bootstrap(
                values,
                seed=stable_u64(seed, "candidate", candidate, opponent),
            )
            per_candidate.append({
                "candidate": candidate,
                "scope": opponent,
                "blocks": len(values),
                "chips_per_hand": mean,
                "ci95_low": low,
                "ci95_high": high,
            })
            for block, value in block_map.items():
                all_blocks[block].append(value)
        aggregate = [sum(v) / len(v) for v in all_blocks.values()]
        mean, low, high = mean_ci_bootstrap(
            aggregate,
            seed=stable_u64(seed, "candidate", candidate, "primary"),
        )
        per_candidate.append({
            "candidate": candidate,
            "scope": "PRIMARY_EQUAL_WEIGHT",
            "blocks": len(aggregate),
            "chips_per_hand": mean,
            "ci95_low": low,
            "ci95_high": high,
        })

    comparisons: list[dict] = []
    pvalues: dict[str, float] = {}
    scopes = sorted(set(cube["DeepCFR"]) & set(cube["HybridDeepCFR"]))
    scopes.append("PRIMARY_EQUAL_WEIGHT")

    for scope in scopes:
        if scope == "PRIMARY_EQUAL_WEIGHT":
            block_keys = sorted(
                set.intersection(
                    *[
                        set(cube[candidate][opponent])
                        for candidate in candidates
                        for opponent in cube[candidate]
                    ]
                )
            )
            differences = []
            for block in block_keys:
                deep = sum(cube["DeepCFR"][opp][block] for opp in cube["DeepCFR"]) / len(cube["DeepCFR"])
                hybrid = sum(cube["HybridDeepCFR"][opp][block] for opp in cube["HybridDeepCFR"]) / len(cube["HybridDeepCFR"])
                differences.append(hybrid - deep)
        else:
            keys = sorted(set(cube["DeepCFR"][scope]) & set(cube["HybridDeepCFR"][scope]))
            differences = [
                cube["HybridDeepCFR"][scope][key] - cube["DeepCFR"][scope][key]
                for key in keys
            ]

        mean, low, high = mean_ci_bootstrap(
            differences,
            seed=stable_u64(seed, "difference", scope),
        )
        p = sign_flip_pvalue(
            differences,
            seed=stable_u64(seed, "permutation", scope),
        )
        wins, ties, losses = win_tie_loss(differences)
        key = str(scope)
        pvalues[key] = p
        comparisons.append({
            "scope": scope,
            "blocks": len(differences),
            "hybrid_minus_blueprint_cph": mean,
            "ci95_low": low,
            "ci95_high": high,
            "p_sign_flip": p,
            "cohen_dz": cohen_dz(differences),
            "wins": wins,
            "ties": ties,
            "losses": losses,
        })

    adjusted = holm_adjust({k: v for k, v in pvalues.items() if k != "PRIMARY_EQUAL_WEIGHT"})
    for row in comparisons:
        if row["scope"] == "PRIMARY_EQUAL_WEIGHT":
            row["p_holm_secondary"] = ""
            row["is_primary_hypothesis"] = 1
        else:
            row["p_holm_secondary"] = adjusted[str(row["scope"])]
            row["is_primary_hypothesis"] = 0

    return per_candidate, comparisons
