
from __future__ import annotations

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "artifacts" / "m9_multi_seed"
OUTPUT_ROOT = MODEL_ROOT


def load_q_tables():
    """Load one saved Q-table for each training seed."""

    q_tables = {}

    seed_dirs = sorted(
        MODEL_ROOT.glob("seed_*"),
        key=lambda path: int(path.name.split("_")[1]),
    )

    for seed_dir in seed_dirs:
        seed = int(seed_dir.name.split("_")[1])
        model_files = list((seed_dir / "models").glob("*.npy"))

        if len(model_files) != 1:
            raise ValueError(
                f"Expected exactly one .npy Q-table for seed {seed}, "
                f"found {len(model_files)}: {model_files}"
            )

        q_table = np.load(model_files[0])

        if q_table.ndim != 2:
            raise ValueError(
                f"Invalid Q-table shape for seed {seed}: {q_table.shape}"
            )

        q_tables[seed] = q_table

        print(
            f"Loaded seed {seed}: "
            f"shape={q_table.shape}, file={model_files[0].name}"
        )

    if len(q_tables) < 2:
        raise ValueError("At least two trained models are required.")

    shapes = {table.shape for table in q_tables.values()}

    if len(shapes) != 1:
        raise ValueError(f"Q-table shapes do not match: {shapes}")

    return q_tables


def calculate_policy_diversity(q_tables):
    """Compare greedy policies across all states."""

    policies = {
        seed: np.argmax(q_table, axis=1)
        for seed, q_table in q_tables.items()
    }

    pairwise_rows = []
    seed_disagreements = {seed: [] for seed in policies}

    for seed_a, seed_b in combinations(policies, 2):
        policy_a = policies[seed_a]
        policy_b = policies[seed_b]

        different_actions = int(np.sum(policy_a != policy_b))
        total_states = len(policy_a)
        disagreement_rate = different_actions / total_states

        pairwise_rows.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "different_actions": different_actions,
            "total_states": total_states,
            "disagreement_rate": disagreement_rate,
        })

        seed_disagreements[seed_a].append(disagreement_rate)
        seed_disagreements[seed_b].append(disagreement_rate)

    pairwise_df = pd.DataFrame(pairwise_rows)

    per_seed_df = pd.DataFrame([
        {
            "seed": seed,
            "mean_disagreement_with_other_models": np.mean(rates),
        }
        for seed, rates in seed_disagreements.items()
    ])

    overall_mean = pairwise_df["disagreement_rate"].mean()
    overall_min = pairwise_df["disagreement_rate"].min()
    overall_max = pairwise_df["disagreement_rate"].max()

    summary_df = pd.DataFrame([
        {
            "number_of_models": len(policies),
            "number_of_pairs": len(pairwise_df),
            "number_of_states": len(next(iter(policies.values()))),
            "mean_pairwise_disagreement": overall_mean,
            "minimum_pairwise_disagreement": overall_min,
            "maximum_pairwise_disagreement": overall_max,
        }
    ])

    return pairwise_df, per_seed_df, summary_df


def main():
    q_tables = load_q_tables()

    pairwise_df, per_seed_df, summary_df = (
        calculate_policy_diversity(q_tables)
    )

    pairwise_path = OUTPUT_ROOT / "policy_pairwise_disagreement.csv"
    per_seed_path = OUTPUT_ROOT / "policy_seed_disagreement.csv"
    summary_path = OUTPUT_ROOT / "policy_diversity_summary.csv"

    pairwise_df.to_csv(pairwise_path, index=False)
    per_seed_df.to_csv(per_seed_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\nPAIRWISE POLICY DISAGREEMENT")
    print(pairwise_df.to_string(index=False))

    print("\nPER-SEED POLICY DISAGREEMENT")
    print(per_seed_df.to_string(index=False))

    print("\nOVERALL POLICY DIVERSITY")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(pairwise_path)
    print(per_seed_path)
    print(summary_path)


if __name__ == "__main__":
    main()
