
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mlops.runner import run_experiment


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run a Taxi Q-learning MLflow experiment."
    )

    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--discount-factor", type=float, default=None)
    parser.add_argument("--epsilon-decay", type=float, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--evaluation-episodes", type=int, default=None)

    return parser.parse_args()


def main():
    args = parse_arguments()

    overrides = {}

    optional_overrides = {
        "learning_rate": args.learning_rate,
        "discount_factor": args.discount_factor,
        "epsilon_decay": args.epsilon_decay,
        "episodes": args.episodes,
        "seed": args.seed,
        "evaluation_episodes": args.evaluation_episodes,
    }

    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value

    result = run_experiment(
        config_path=args.config,
        run_name=args.run_name,
        overrides=overrides,
    )

    print()
    print("=" * 60)
    print("Experiment completed")
    print("=" * 60)
    print(f"Training episodes: {result.metrics.episode_count}")
    print(f"Average reward: {result.metrics.average_reward:.3f}")
    print(f"Average steps: {result.metrics.average_steps:.3f}")
    print(f"Training success rate: {result.metrics.success_rate:.3%}")

    if hasattr(result, "evaluation"):
        q_result = result.evaluation["q_learning"]
        random_result = result.evaluation["random"]

        print("\nEvaluation results")
        print(f"Evaluation episodes: {q_result.episode_count}")
        print(f"Q-learning success rate: {q_result.success_rate:.3%}")
        print(f"Random-policy success rate: {random_result.success_rate:.3%}")


if __name__ == "__main__":
    main()
