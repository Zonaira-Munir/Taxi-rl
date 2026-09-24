from __future__ import annotations

import argparse
import json

from taxi_rl.agent import QLearningAgent
from taxi_rl.artifacts import (
    ensure_directories,
    save_q_table,
    save_q_table_metadata,
    save_training_metrics,
)
from taxi_rl.config import load_config
from taxi_rl.environment import (
    create_environment,
    validate_environment,
)
from taxi_rl.plotting import (
    plot_epsilon,
    plot_rewards,
    plot_steps,
)
from taxi_rl.training import train_agent


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Train a Q-learning agent on Taxi-v4."
    )

    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to training configuration.",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override number of training episodes.",
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    config = load_config(args.config)

    environment_config = config["environment"]
    training_config = config["training"]
    agent_config = config["agent"]
    exploration_config = config["exploration"]
    reproducibility_config = config["reproducibility"]
    artifacts_config = config["artifacts"]

    episodes = (
        args.episodes
        if args.episodes is not None
        else training_config["episodes"]
    )

    seed = reproducibility_config["seed"]

    env = create_environment(
        env_name=environment_config["name"],
        seed=seed,
    )

    validate_environment(env)

    ensure_directories(
        model_dir=artifacts_config["model_dir"],
        metrics_dir=artifacts_config["metrics_dir"],
        plots_dir=artifacts_config["plots_dir"],
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=agent_config["learning_rate"],
        discount_factor=agent_config["discount_factor"],
        epsilon=exploration_config["epsilon_start"],
        epsilon_min=exploration_config["epsilon_min"],
        epsilon_decay=exploration_config["epsilon_decay"],
        seed=seed,
    )

    print()
    print("=" * 60)
    print("Taxi-v4 Q-Learning Training")
    print("=" * 60)
    print(f"Environment: {environment_config['name']}")
    print(f"Episodes:    {episodes}")
    print(f"Seed:        {seed}")
    print(f"Learning rate: {agent.learning_rate}")
    print(f"Discount factor: {agent.discount_factor}")
    print(f"Epsilon decay: {agent.epsilon_decay}")
    print("=" * 60)
    print()

    result = train_agent(
        env=env,
        agent=agent,
        episodes=episodes,
        max_steps=environment_config["max_steps"],
        log_interval=training_config["log_interval"],
    )

    env.close()

    q_table_path = save_q_table(
        result.q_table,
        artifacts_config["model_dir"],
    )

    metrics_path = save_training_metrics(
        result.metrics,
        artifacts_config["metrics_dir"],
    )

    metadata = {
        "environment": environment_config["name"],
        "episodes": episodes,
        "seed": seed,
        "state_size": agent.state_size,
        "action_size": agent.action_size,
        "learning_rate": agent.learning_rate,
        "discount_factor": agent.discount_factor,
        "epsilon_start": exploration_config["epsilon_start"],
        "epsilon_min": agent.epsilon_min,
        "epsilon_decay": agent.epsilon_decay,
        "final_epsilon": agent.epsilon,
        "average_reward": result.metrics.average_reward,
        "average_steps": result.metrics.average_steps,
        "success_rate": result.metrics.success_rate,
    }

    metadata_path = save_q_table_metadata(
        metadata,
        artifacts_config["model_dir"],
    )

    plot_rewards(
        result.metrics,
        artifacts_config["plots_dir"],
        training_config["rolling_window"],
    )

    plot_steps(
        result.metrics,
        artifacts_config["plots_dir"],
        training_config["rolling_window"],
    )

    plot_epsilon(
        result.metrics,
        artifacts_config["plots_dir"],
    )

    print()
    print("=" * 60)
    print("Training Complete")
    print("=" * 60)

    print(
        f"Average reward: "
        f"{result.metrics.average_reward:.3f}"
    )

    print(
        f"Average steps: "
        f"{result.metrics.average_steps:.3f}"
    )

    print(
        f"Success rate: "
        f"{result.metrics.success_rate:.3%}"
    )

    print(
        f"Final epsilon: "
        f"{agent.epsilon:.6f}"
    )

    print()
    print("Artifacts:")
    print(f"  Q-table:  {q_table_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"  Metrics:  {metrics_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()