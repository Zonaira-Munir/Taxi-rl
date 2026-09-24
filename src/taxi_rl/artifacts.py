from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taxi_rl.metrics import TrainingMetrics


def ensure_directories(
    model_dir: str,
    metrics_dir: str,
    plots_dir: str,
) -> None:

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(metrics_dir).mkdir(parents=True, exist_ok=True)
    Path(plots_dir).mkdir(parents=True, exist_ok=True)


def make_json_serializable(value: Any) -> Any:
    """Convert NumPy/Pandas values into JSON-compatible Python types."""

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_serializable(item)
            for item in value
        ]

    return value


def save_q_table(
    q_table: np.ndarray,
    model_dir: str,
) -> Path:

    path = Path(model_dir) / "q_table.npy"

    np.save(path, q_table)

    return path


def save_q_table_metadata(
    metadata: dict,
    model_dir: str,
) -> Path:

    path = Path(model_dir) / "q_table_metadata.json"
    serializable_metadata = make_json_serializable(
        metadata
    )


    with path.open("w", encoding="utf-8") as file:
        json.dump(
            serializable_metadata,
            file,
            indent=4,
        )

    return path


def save_training_metrics(
    metrics: TrainingMetrics,
    metrics_dir: str,
) -> Path:

    path = Path(metrics_dir) / "training_metrics.csv"

    dataframe = pd.DataFrame(
        {
            "episode": range(
                1,
                metrics.episode_count + 1,
            ),
            "reward": metrics.rewards,
            "steps": metrics.steps,
            "epsilon": metrics.epsilons,
            "success": metrics.successes,
        }
    )

    dataframe.to_csv(
        path,
        index=False,
    )

    return path

def save_evaluation_metrics(
    result,
    metrics_dir: str,
    policy_name: str,
    ) -> Path:

    path = (
        Path(metrics_dir)
        / f"{policy_name}_evaluation.csv"
    )

    dataframe = pd.DataFrame(
        {
            "episode": range(
                1,
                result.episode_count + 1,
            ),
            "reward": result.rewards,
            "steps": result.steps,
            "success": result.successes,
        }
    )

    dataframe.to_csv(
        path,
        index=False,
    )

    return path