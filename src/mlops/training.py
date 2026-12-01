from __future__ import annotations

import mlflow

from taxi_rl.training import (
    TrainingResult,
    train_agent,
)

from mlops.tracking import (
    start_experiment,
    log_rl_parameters,
    end_experiment,
    log_episode_metrics,
    log_training_summary,
    log_q_table_artifact,
    log_learning_curve,
    log_effective_config,
)



def train_with_mlflow(
    env,
    agent,
    episodes: int,
    max_steps: int | None = None,
    seed: int = 42,
    run_name: str | None = None,
    experiment_name: str = "Taxi-Route-Optimization",
    config: dict | None = None,
    keep_run_open: bool = False,
) -> TrainingResult:
    """
    Train a Q-learning agent while tracking
    the experiment configuration with MLflow.
    """
    
    max_steps_for_tracking = (
        0 if max_steps is None else max_steps
    )

    run = start_experiment(
        run_name=run_name,
        experiment_name=experiment_name,
        tags={
            "project": "Taxi-Route-Optimization",
            "algorithm": "Q-learning",
            "environment": "Taxi-v4",
        },
    )

    status = "FAILED"

    try:
        if config is not None:
            log_effective_config(config)

        log_rl_parameters(
            learning_rate=agent.learning_rate,
            discount_factor=agent.discount_factor,
            epsilon_start=agent.epsilon,
            epsilon_min=agent.epsilon_min,
            epsilon_decay=agent.epsilon_decay,
            episodes=episodes,
            max_steps=max_steps_for_tracking,
            seed=seed,
        )

        result = train_agent(
            env=env,
            agent=agent,
            episodes=episodes,
            max_steps=max_steps,
        )

        log_episode_metrics(result.metrics)
        log_training_summary(result.metrics)
        log_q_table_artifact(result.q_table)
        log_learning_curve(result.metrics)

        status = "FINISHED"
        return result

    finally:
        if (
            not keep_run_open
            and mlflow.active_run() is not None
        ):
            end_experiment(status=status)