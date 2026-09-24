from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
from taxi_rl.metrics import TrainingMetrics

def plot_rewards(metrics: TrainingMetrics, output_dir: str, rolling_window: int = 100) -> Path:
    output_path = Path(output_dir) / "reward_curve.png"
    plt.figure(figsize=(10, 5))
    plt.plot(metrics.rewards, alpha=0.3,label="Episode Reward" )

    rolling = metrics.rolling_rewards(rolling_window)

    if len(metrics.rewards) >= rolling_window:
        x = range(rolling_window, len(metrics.rewards) + 1)
    else:
        x = [len(metrics.rewards)]
    plt.plot(x, rolling, label=f"Rolling Mean ({rolling_window})")

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Taxi-v4 Training Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)

    plt.close()

    return output_path

def plot_steps(metrics: TrainingMetrics, output_dir: str, rolling_window: int = 100) -> Path:
    output_path = Path(output_dir) / "steps_curve.png"

    plt.figure(figsize=(10, 5))

    plt.plot(metrics.steps, alpha=0.3, label="Episode Steps")

    rolling = metrics.rolling_steps(rolling_window)

    if len(metrics.steps) >= rolling_window:
        x = range(rolling_window, len(metrics.steps) + 1)
    else:
        x = [len(metrics.steps)]

    plt.plot(x, rolling, label=f"Rolling Mean ({rolling_window})")

    plt.xlabel("Episode")
    plt.ylabel("Steps")
    plt.title("Taxi-v4 Steps per Episode")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    return output_path

def plot_epsilon(
    metrics: TrainingMetrics,
    output_dir: str,
    ) -> Path:

    output_path = Path(output_dir) / "epsilon_curve.png"

    plt.figure(figsize=(10, 5))

    plt.plot(
        metrics.epsilons,
    )

    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title("Epsilon Decay")
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    return output_path

def plot_evaluation_rewards(
    q_learning_result,
    random_result,
    output_dir: str,
    ) -> Path:

    output_path = (
        Path(output_dir)
        / "evaluation_reward_comparison.png"
    )

    plt.figure(figsize=(10, 5))

    plt.hist(
        q_learning_result.rewards,
        alpha=0.6,
        label="Q-learning",
    )

    plt.hist(
        random_result.rewards,
        alpha=0.6,
        label="Random",
    )

    plt.xlabel("Episode Reward")
    plt.ylabel("Frequency")
    plt.title("Evaluation Reward Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    return output_path

def plot_evaluation_steps(
    q_learning_result,
    random_result,
    output_dir: str,
    ) -> Path:

    output_path = (
        Path(output_dir)
        / "evaluation_steps_comparison.png"
    )

    plt.figure(figsize=(10, 5))

    plt.hist(
        q_learning_result.steps,
        alpha=0.6,
        label="Q-learning",
    )

    plt.hist(
        random_result.steps,
        alpha=0.6,
        label="Random",
    )

    plt.xlabel("Steps")
    plt.ylabel("Frequency")
    plt.title("Evaluation Steps Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    return output_path