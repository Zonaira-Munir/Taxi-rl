
from __future__ import annotations

from pathlib import Path

from taxi_rl.agent import QLearningAgent
from taxi_rl.config import load_config
from taxi_rl.environment import (
    create_environment,
    validate_environment,
)
from mlops.training import train_with_mlflow
from mlops.tracking import (
    log_evaluation_metrics,
    end_experiment,
)
from taxi_rl.artifacts import (
    ensure_directories,
    save_q_table,
    save_q_table_metadata,
    save_evaluation_metrics,
)
from taxi_rl.evaluation import (
    evaluate_q_table,
    evaluate_random_policy,
)


def run_experiment(
    config_path: str | Path = "configs/config.yaml",
    run_name: str | None = None,
    overrides: dict | None = None,
):
    """
    Run a complete Taxi Q-learning experiment
    using the central YAML configuration.
    """

    config = load_config(config_path)

    if overrides is None:
        overrides = {}

    environment_config = config["environment"]
    training_config = config["training"]
    agent_config = config["agent"]
    exploration_config = config["exploration"]
    reproducibility_config = config["reproducibility"]
    mlflow_config = config["mlflow"]
    artifacts_config = config["artifacts"]
    evaluation_episodes = overrides.get(
        "evaluation_episodes",
        100,
    )

    evaluation_seed = overrides.get(
        "evaluation_seed",
        10_000,
    )
    independent_evaluation_seed = overrides.get(
        "independent_evaluation_seed",
        20_000,
    )

    independent_evaluation_episodes = overrides.get(
        "independent_evaluation_episodes",
        evaluation_episodes,
    )

    if "learning_rate" in overrides:
        agent_config["learning_rate"] = overrides["learning_rate"]

    if "discount_factor" in overrides:
        agent_config["discount_factor"] = overrides["discount_factor"]

    if "epsilon_decay" in overrides:
        exploration_config["epsilon_decay"] = overrides["epsilon_decay"]

    if "episodes" in overrides:
        training_config["episodes"] = overrides["episodes"]

    if "seed" in overrides:
        reproducibility_config["seed"] = overrides["seed"]

    effective_config = {
        "environment": environment_config,
        "training": training_config,
        "agent": agent_config,
        "exploration": exploration_config,
        "reproducibility": reproducibility_config,
        "mlflow": mlflow_config,
        "evaluation": {
            "episodes": evaluation_episodes,
            "seed": evaluation_seed,
            "independent_episodes": independent_evaluation_episodes,
            "independent_seed": independent_evaluation_seed,
     },
    }

    env = create_environment(
        seed=reproducibility_config["seed"],
    )

    mlflow_run_open = False
    experiment_status = "FAILED"

    try:
        validate_environment(env)

        agent = QLearningAgent(
            state_size=env.observation_space.n,
            action_size=env.action_space.n,
            learning_rate=agent_config["learning_rate"],
            discount_factor=agent_config["discount_factor"],
            epsilon=exploration_config["epsilon_start"],
            epsilon_min=exploration_config["epsilon_min"],
            epsilon_decay=exploration_config["epsilon_decay"],
            seed=reproducibility_config["seed"],
        )

        if mlflow_config["enabled"]:
            mlflow_run_open = True

            result = train_with_mlflow(
                env=env,
                agent=agent,
                episodes=training_config["episodes"],
                max_steps=environment_config["max_steps"],
                seed=reproducibility_config["seed"],
                run_name=run_name,
                experiment_name=mlflow_config["experiment_name"],
                config=effective_config,
                keep_run_open=True,
            )
        else:
            from taxi_rl.training import train_agent

            result = train_agent(
                env=env,
                agent=agent,
                episodes=training_config["episodes"],
                max_steps=environment_config["max_steps"],
                log_interval=training_config["log_interval"],
            )

        ensure_directories(
            model_dir=artifacts_config["model_dir"],
            metrics_dir=artifacts_config["metrics_dir"],
            plots_dir=artifacts_config["plots_dir"],
        )

        save_q_table(
            q_table=result.q_table,
            model_dir=artifacts_config["model_dir"],
        )

        save_q_table_metadata(
            metadata={
                "environment": environment_config["name"],
                "state_count": int(result.q_table.shape[0]),
                "action_count": int(result.q_table.shape[1]),
                "dtype": str(result.q_table.dtype),
                "shape": list(result.q_table.shape),
                "seed": reproducibility_config["seed"],
            },
            model_dir=artifacts_config["model_dir"],
        )

        # evaluation_episodes = overrides.get("evaluation_episodes", 100)

        evaluation_env = create_environment(
            seed=reproducibility_config["seed"],
        )

        try:
            validate_environment(evaluation_env)

            q_learning_result = evaluate_q_table(
                env=evaluation_env,
                q_table=result.q_table,
                episodes=evaluation_episodes,
                max_steps=environment_config["max_steps"],
                seed=evaluation_seed,
            )

            random_result = evaluate_random_policy(
                env=evaluation_env,
                episodes=evaluation_episodes,
                max_steps=environment_config["max_steps"],
                seed=evaluation_seed,
            )

            independent_q_learning_result = evaluate_q_table(
                        env=evaluation_env,
                        q_table=result.q_table,
                        episodes=independent_evaluation_episodes,
                        max_steps=environment_config["max_steps"],
                        seed=independent_evaluation_seed,
                    )
            
            independent_random_result = evaluate_random_policy(
                        env=evaluation_env,
                        episodes=independent_evaluation_episodes,
                        max_steps=environment_config["max_steps"],
                        seed=independent_evaluation_seed,
                    )
        finally:
            evaluation_env.close()


        result.evaluation = {
            "q_learning": q_learning_result,
            "random": random_result,
            "independent_q_learning": independent_q_learning_result,
            "independent_random": independent_random_result,
        }

        save_evaluation_metrics(
            result=q_learning_result,
            metrics_dir=artifacts_config["metrics_dir"],
            policy_name="q_learning",
        )

        save_evaluation_metrics(
            result=random_result,
            metrics_dir=artifacts_config["metrics_dir"],
            policy_name="random",
        )

        save_evaluation_metrics(
            result=independent_q_learning_result,
            metrics_dir=artifacts_config["metrics_dir"],
            policy_name="q_learning_independent",
        )

        save_evaluation_metrics(
            result=independent_random_result,
            metrics_dir=artifacts_config["metrics_dir"],
            policy_name="random_independent",
        )

        if mlflow_config["enabled"]:
            log_evaluation_metrics(
                q_learning_result=q_learning_result,
                random_result=random_result,
            )

            end_experiment(status="FINISHED")
            mlflow_run_open = False
            experiment_status = "FINISHED"

        return result

    finally:
        if mlflow_run_open:
            import mlflow

            if mlflow.active_run() is not None:
                mlflow.end_run(status=experiment_status)

        env.close()
