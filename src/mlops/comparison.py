
from __future__ import annotations

import mlflow
import pandas as pd

from mlops.tracking import DEFAULT_EXPERIMENT_NAME


COMPARISON_COLUMNS = [
    "run_name",
    "run_id",
    "status",
    "learning_rate",
    "discount_factor",
    "epsilon_decay",
    "eval_q_learning_success_rate",
    "eval_q_learning_average_reward",
    "eval_q_learning_average_steps",
    "eval_random_success_rate",
    "eval_random_average_reward",
    "eval_random_average_steps",
]


def compare_experiments(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> pd.DataFrame:
    """
    Retrieve completed and failed MLflow runs and compare
    their parameters and evaluation metrics.

    Does not start training or modify existing runs.
    """

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        raise ValueError(
            f"MLflow experiment '{experiment_name}' was not found."
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        output_format="pandas",
    )

    if runs.empty:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)

    column_mapping = {
        "tags.mlflow.runName": "run_name",
        "run_id": "run_id",
        "status": "status",
        "params.learning_rate": "learning_rate",
        "params.discount_factor": "discount_factor",
        "params.epsilon_decay": "epsilon_decay",
        "metrics.eval_q_learning_success_rate":
            "eval_q_learning_success_rate",
        "metrics.eval_q_learning_average_reward":
            "eval_q_learning_average_reward",
        "metrics.eval_q_learning_average_steps":
            "eval_q_learning_average_steps",
        "metrics.eval_random_success_rate":
            "eval_random_success_rate",
        "metrics.eval_random_average_reward":
            "eval_random_average_reward",
        "metrics.eval_random_average_steps":
            "eval_random_average_steps",
    }

    comparison = runs.reindex(
        columns=column_mapping.keys()
    ).rename(
        columns=column_mapping
    )

    numeric_columns = [
        column
        for column in COMPARISON_COLUMNS
        if column not in {"run_name", "run_id", "status"}
    ]

    for column in numeric_columns:
        comparison[column] = pd.to_numeric(
            comparison[column],
            errors="coerce",
        )

    
    comparison = comparison[COMPARISON_COLUMNS]

    # Keep only runs that have Q-learning evaluation results.
    comparison = comparison.dropna(
        subset=["eval_q_learning_success_rate"]
    )

    return comparison.sort_values(
        by="eval_q_learning_success_rate",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

