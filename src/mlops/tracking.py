from __future__ import annotations
import os
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import mlflow
import json
import tempfile
import numpy as np


DEFAULT_EXPERIMENT_NAME = "Taxi-Route-Optimization"


def configure_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """
    Configure the MLflow experiment.

    If MLFLOW_TRACKING_URI is defined, use that
    tracking server. Otherwise MLflow's existing
    tracking configuration is preserved.

    Returns:
        The MLflow experiment ID.
    """

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI"
    )

    if tracking_uri:
        mlflow.set_tracking_uri(
            tracking_uri
        )

    mlflow.set_experiment(
        experiment_name
    )

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{experiment_name}' "
            "could not be created or retrieved."
        )

    return experiment.experiment_id


def start_experiment(
    run_name: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
):
    """
    Start an MLflow training run.
    """

    configure_mlflow(
        experiment_name
    )

    run = mlflow.start_run(
        run_name=run_name
    )

    if params:
        mlflow.log_params(
            params
        )

    if tags:
        mlflow.set_tags(
            tags
        )

    return run

def log_rl_parameters(
    learning_rate: float,
    discount_factor: float,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay: float,
    episodes: int,
    max_steps: int,
    seed: int,
):
    """
    Log the Q-learning experiment configuration.
    """

    mlflow.log_params(
        {
            "algorithm": "Q-learning",
            "environment": "Taxi-v4",
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "epsilon_start": epsilon_start,
            "epsilon_min": epsilon_min,
            "epsilon_decay": epsilon_decay,
            "episodes": episodes,
            "max_steps": max_steps,
            "seed": seed,
        }
    )

def log_episode_metrics(metrics) -> None:
    """
    Log episode-level training metrics to MLflow.
    """

    for episode_index in range(metrics.episode_count):
        mlflow.log_metrics(
            {
                "episode_reward": metrics.rewards[episode_index],
                "episode_steps": metrics.steps[episode_index],
                "epsilon": metrics.epsilons[episode_index],
                "success": int(metrics.successes[episode_index]),
            },
            step=episode_index + 1,
        )

def log_training_summary(metrics) -> None:
    """
    Log aggregate training metrics to MLflow.
    """

    mlflow.log_metrics(
        {
            "average_reward": metrics.average_reward,
            "average_steps": metrics.average_steps,
            "success_rate": metrics.success_rate,
            "episode_count": metrics.episode_count,
            "final_epsilon": (
                metrics.epsilons[-1]
                if metrics.epsilons
                else 0.0
            ),
        }
    )

def log_training_metrics(
    metrics: dict[str, float],
    step: int | None = None,
):
    """
    Log training metrics to the active MLflow run.
    """

    if step is None:
        mlflow.log_metrics(
            metrics
        )
    else:
        mlflow.log_metrics(
            metrics,
            step=step,
        )


def log_artifact(
    path: str | Path,
    artifact_path: str | None = None,
):
    """
    Log a file or artifact directory.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Artifact does not exist: {path}"
        )

    mlflow.log_artifact(
        str(path),
        artifact_path=artifact_path,
    )


def end_experiment(
    status: str = "FINISHED",
):
    """
    End the active MLflow run.
    """

    mlflow.end_run(
        status=status
    )

def log_q_table_artifact(
    q_table: np.ndarray,
) -> None:
    """
    Log the trained Q-table and its metadata
    as MLflow artifacts.
    """

    if not isinstance(q_table, np.ndarray):
        raise TypeError(
            "q_table must be a numpy.ndarray."
        )

    if q_table.ndim != 2:
        raise ValueError(
            "q_table must be a 2-dimensional array."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:

        tmp_path = Path(tmp_dir)

        q_table_path = (
            tmp_path / "q_table.npy"
        )

        metadata_path = (
            tmp_path / "q_table_metadata.json"
        )

        np.save(
            q_table_path,
            q_table,
        )

        metadata = {
            "state_count": int(
                q_table.shape[0]
            ),
            "action_count": int(
                q_table.shape[1]
            ),
            "dtype": str(
                q_table.dtype
            ),
            "shape": list(
                q_table.shape
            ),
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

        mlflow.log_artifact(
            str(q_table_path),
            artifact_path="model",
        )

        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="model",
        )

def log_learning_curve(
    metrics,
    window: int = 100,
) -> None:
    """
    Create and log the RL learning curve as an MLflow artifact.
    """

    if metrics.episode_count == 0:
        return

    episodes = np.arange(
        1,
        metrics.episode_count + 1,
    )

    rewards = np.asarray(
        metrics.rewards,
        dtype=float,
    )

    steps = np.asarray(
        metrics.steps,
        dtype=float,
    )

    epsilons = np.asarray(
        metrics.epsilons,
        dtype=float,
    )

    rolling_rewards = (
        metrics.rolling_rewards(window)
    )

    rolling_steps = (
        metrics.rolling_steps(window)
    )

    with tempfile.TemporaryDirectory() as tmp_dir:

        plot_path = (
            Path(tmp_dir)
            / "learning_curve.png"
        )

        fig, axes = plt.subplots(
            3,
            1,
            figsize=(10, 12),
        )

        # -----------------------------------------
        # REWARD
        # -----------------------------------------

        axes[0].plot(
            episodes,
            rewards,
            linewidth=1,
            alpha=0.35,
            label="Episode Reward",
        )

        if len(rewards) >= window:

            rolling_episode_axis = np.arange(
                window,
                len(rewards) + 1,
            )

        else:

            rolling_episode_axis = np.array(
                [len(rewards)]
            )

        axes[0].plot(
            rolling_episode_axis,
            rolling_rewards,
            linewidth=2,
            label=f"Rolling Reward ({window})",
        )

        axes[0].set_title(
            "Taxi-v4 Learning Curve — Reward"
        )

        axes[0].set_xlabel(
            "Episode"
        )

        axes[0].set_ylabel(
            "Reward"
        )

        axes[0].grid(
            True,
            alpha=0.3,
        )

        axes[0].legend()

        # -----------------------------------------
        # STEPS
        # -----------------------------------------

        axes[1].plot(
            episodes,
            steps,
            linewidth=1,
            alpha=0.35,
            label="Episode Steps",
        )

        if len(steps) >= window:

            rolling_steps_axis = np.arange(
                window,
                len(steps) + 1,
            )

        else:

            rolling_steps_axis = np.array(
                [len(steps)]
            )

        axes[1].plot(
            rolling_steps_axis,
            rolling_steps,
            linewidth=2,
            label=f"Rolling Steps ({window})",
        )

        axes[1].set_title(
            "Taxi-v4 Learning Curve — Steps"
        )

        axes[1].set_xlabel(
            "Episode"
        )

        axes[1].set_ylabel(
            "Steps"
        )

        axes[1].grid(
            True,
            alpha=0.3,
        )

        axes[1].legend()

        # -----------------------------------------
        # EPSILON
        # -----------------------------------------

        axes[2].plot(
            episodes,
            epsilons,
            linewidth=2,
            label="Epsilon",
        )

        axes[2].set_title(
            "Exploration Decay"
        )

        axes[2].set_xlabel(
            "Episode"
        )

        axes[2].set_ylabel(
            "Epsilon"
        )

        axes[2].grid(
            True,
            alpha=0.3,
        )

        axes[2].legend()

        fig.tight_layout()

        fig.savefig(
            plot_path,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

        mlflow.log_artifact(
            str(plot_path),
            artifact_path="plots",
        )

def log_effective_config(
    config: dict,
) -> None:
    """
    Save the effective experiment configuration
    as an MLflow artifact.
    """

    with tempfile.TemporaryDirectory() as tmp_dir:

        config_path = (
            Path(tmp_dir)
            / "effective_config.json"
        )

        config_path.write_text(
            json.dumps(
                config,
                indent=2,
            ),
            encoding="utf-8",
        )

        mlflow.log_artifact(
            str(config_path),
            artifact_path="config",
        )


def log_evaluation_metrics(
    q_learning_result,
    random_result,
) -> None:
    """
    Log evaluation metrics for Q-learning and random policies
    to the currently active MLflow run.
    """

    mlflow.log_metrics(
        {
            "eval_q_learning_average_reward": (
                q_learning_result.average_reward
            ),
            "eval_q_learning_reward_std": (
                q_learning_result.reward_std
            ),
            "eval_q_learning_average_steps": (
                q_learning_result.average_steps
            ),
            "eval_q_learning_success_rate": (
                q_learning_result.success_rate
            ),
            "eval_random_average_reward": (
                random_result.average_reward
            ),
            "eval_random_reward_std": (
                random_result.reward_std
            ),
            "eval_random_average_steps": (
                random_result.average_steps
            ),
            "eval_random_success_rate": (
                random_result.success_rate
            ),
        }
    )
