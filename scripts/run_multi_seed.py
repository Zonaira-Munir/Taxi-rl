
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mlops.runner import run_experiment


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate Taxi Q-learning across multiple random seeds."
    )

    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Seeds to evaluate, e.g. --seeds 42 43 44 45 46",
    )
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--evaluation-episodes", type=int, default=1000)

    return parser.parse_args()


def main():
    args = parse_arguments()

    if not args.seeds:
        raise ValueError("Provide at least one seed.")

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")

    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("--episodes must be positive.")

    if args.evaluation_episodes <= 0:
        raise ValueError("--evaluation-episodes must be positive.")

    config_path = Path(args.config).resolve()

    with config_path.open("r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    output_root = PROJECT_ROOT / "artifacts" / "m9_multi_seed"
    output_root.mkdir(parents=True, exist_ok=True)

    rows = []

    with tempfile.TemporaryDirectory(prefix="taxi_m9_") as temp_dir:
        temp_root = Path(temp_dir)

        for seed in args.seeds:
            print(f"\n{'=' * 60}")
            print(f"Running experiment with seed {seed}")
            print(f"{'=' * 60}")

            run_config = {
                key: value.copy() if isinstance(value, dict) else value
                for key, value in base_config.items()
            }

            seed_root = output_root / f"seed_{seed}"

            # Give each seed separate artifact directories.
            run_config["artifacts"] = {
                "model_dir": str(seed_root / "models"),
                "metrics_dir": str(seed_root / "metrics"),
                "plots_dir": str(seed_root / "plots"),
            }

            temporary_config = temp_root / f"config_seed_{seed}.yaml"

            with temporary_config.open("w", encoding="utf-8") as file:
                yaml.safe_dump(run_config, file, sort_keys=False)

            overrides = {
                "seed": seed,
                "evaluation_seed": 10_000,
                "evaluation_episodes": args.evaluation_episodes,
                "independent_evaluation_seed": 20_000,
                "independent_evaluation_episodes": args.evaluation_episodes,
            }

            if args.episodes is not None:
                overrides["episodes"] = args.episodes

            result = run_experiment(
                config_path=temporary_config,
                run_name=f"m9-seed-{seed}",
                overrides=overrides,
            )

            q_eval = result.evaluation["q_learning"]
            random_eval = result.evaluation["random"]

            independent_q_eval = result.evaluation["independent_q_learning"]
            independent_random_eval = result.evaluation["independent_random"]

            rows.append({
                "evaluation_episodes": args.evaluation_episodes,
                "evaluation_seed": 10_000,
                "independent_evaluation_seed": 20_000,
                "seed": seed,
                "training_episodes": result.metrics.episode_count,
                "training_success_rate": result.metrics.success_rate,

                "q_learning_success_rate": q_eval.success_rate,
                "q_learning_average_reward": q_eval.average_reward,
                "q_learning_average_steps": q_eval.average_steps,

                "random_success_rate": random_eval.success_rate,
                "random_average_reward": random_eval.average_reward,
                "random_average_steps": random_eval.average_steps,

                "independent_q_learning_success_rate": independent_q_eval.success_rate,
                "independent_q_learning_average_reward": independent_q_eval.average_reward,
                "independent_q_learning_average_steps": independent_q_eval.average_steps,

                "independent_random_success_rate": independent_random_eval.success_rate,
                "independent_random_average_reward": independent_random_eval.average_reward,
                "independent_random_average_steps": independent_random_eval.average_steps,
            })

            print(f"Q-learning evaluation success: {q_eval.success_rate:.2%}")
            print(f"Independent Q-learning success: {independent_q_eval.success_rate:.2%}")
            print(f"Random-policy evaluation success: {random_eval.success_rate:.2%}")
            print(f"Independent random-policy success: {independent_random_eval.success_rate:.2%}")

    results = pd.DataFrame(rows)

    summary_path = output_root / "multi_seed_results.csv"
    results.to_csv(summary_path, index=False)

    metric_columns = [
        "training_success_rate",

        "q_learning_success_rate",
        "q_learning_average_reward",
        "q_learning_average_steps",

        "random_success_rate",
        "random_average_reward",
        "random_average_steps",

        "independent_q_learning_success_rate",
        "independent_q_learning_average_reward",
        "independent_q_learning_average_steps",

        "independent_random_success_rate",
        "independent_random_average_reward",
        "independent_random_average_steps",
    ]

    summary = results[metric_columns].agg(["mean", "std"]).T
    summary.columns = ["mean", "std"]

    summary_path_stats = output_root / "multi_seed_summary.csv"
    summary.to_csv(summary_path_stats)

    print(f"\n{'=' * 60}")
    print("MULTI-SEED RESULTS")
    print(f"{'=' * 60}")
    print(results.to_string(index=False))

    print("\nMEAN AND STANDARD DEVIATION ACROSS SEEDS")
    print(summary.to_string())

    print(f"\nPer-seed results saved to: {summary_path}")
    print(f"Summary statistics saved to: {summary_path_stats}")


if __name__ == "__main__":
    main()
