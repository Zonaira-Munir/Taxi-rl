from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from taxi_rl.artifacts import save_evaluation_metrics
from taxi_rl.config import load_config
from taxi_rl.environment import (
    create_environment,
    validate_environment,
)
from taxi_rl.evaluation import (
    evaluate_q_table,
    evaluate_random_policy,
)
from taxi_rl.plotting import (
    plot_evaluation_rewards,
    plot_evaluation_steps,
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Evaluate Taxi-v4 policies."
    )

    parser.add_argument(
        "--config",
        default="configs/config.yaml",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--model",
        default="artifacts/models/q_table.npy",
    )

    return parser.parse_args()


def print_results(
    name,
    result,
):

    print()
    print(name)
    print("-" * 45)

    print(
        f"Average reward: "
        f"{result.average_reward:.3f}"
    )

    print(
        f"Reward std:     "
        f"{result.reward_std:.3f}"
    )

    print(
        f"Min reward:     "
        f"{result.min_reward:.3f}"
    )

    print(
        f"Max reward:     "
        f"{result.max_reward:.3f}"
    )

    print(
        f"Average steps:  "
        f"{result.average_steps:.3f}"
    )

    print(
        f"Steps std:      "
        f"{result.steps_std:.3f}"
    )

    print(
        f"Min steps:      "
        f"{result.min_steps}"
    )

    print(
        f"Max steps:      "
        f"{result.max_steps}"
    )

    print(
        f"Success rate:   "
        f"{result.success_rate:.3%}"
    )


def main():

    args = parse_arguments()

    config = load_config(args.config)

    environment_config = config["environment"]
    reproducibility_config = config["reproducibility"]
    artifacts_config = config["artifacts"]

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Q-table not found: {model_path}. "
            "Run training first."
        )

    q_table = np.load(model_path)

    env = create_environment(
        env_name=environment_config["name"],
        seed=reproducibility_config["seed"],
    )

    validate_environment(env)

    print()
    print("=" * 60)
    print("Taxi-v4 Policy Evaluation")
    print("=" * 60)

    print(
        f"Episodes: "
        f"{args.episodes}"
    )

    print(
        f"Seed: "
        f"{reproducibility_config['seed']}"
    )

    print("=" * 60)

    q_learning_result = evaluate_q_table(
        env=env,
        q_table=q_table,
        episodes=args.episodes,
        max_steps=environment_config["max_steps"],
        seed=reproducibility_config["seed"],
    )

    random_result = evaluate_random_policy(
        env=env,
        episodes=args.episodes,
        max_steps=environment_config["max_steps"],
        seed=reproducibility_config["seed"],
    )

    env.close()

    print_results(
        "Q-Learning Policy",
        q_learning_result,
    )

    print_results(
        "Random Baseline",
        random_result,
    )

    q_learning_metrics_path = (
        save_evaluation_metrics(
            q_learning_result,
            artifacts_config["metrics_dir"],
            "q_learning",
        )
    )

    random_metrics_path = (
        save_evaluation_metrics(
            random_result,
            artifacts_config["metrics_dir"],
            "random",
        )
    )

    reward_plot = plot_evaluation_rewards(
        q_learning_result,
        random_result,
        artifacts_config["plots_dir"],
    )

    steps_plot = plot_evaluation_steps(
        q_learning_result,
        random_result,
        artifacts_config["plots_dir"],
    )

    print()
    print("Evaluation artifacts:")
    print(
        f"  Q-learning metrics: "
        f"{q_learning_metrics_path}"
    )

    print(
        f"  Random metrics:     "
        f"{random_metrics_path}"
    )

    print(
        f"  Reward plot:        "
        f"{reward_plot}"
    )

    print(
        f"  Steps plot:         "
        f"{steps_plot}"
    )


if __name__ == "__main__":
    main()