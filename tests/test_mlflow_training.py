import mlflow

from taxi_rl.environment import create_environment
from taxi_rl.agent import QLearningAgent
from mlops.training import train_with_mlflow
import numpy as np


def test_tracked_training_logs_rl_parameters(
    tmp_path,
):

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(
        tracking_uri
    )

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42,
    )

    result = train_with_mlflow(
        env=env,
        agent=agent,
        episodes=2,
        max_steps=20,
        seed=42,
        run_name="parameter-integration-test",
        experiment_name="Taxi-RL-Training-Test",
    )

    assert result is not None

    assert result.q_table.shape == (
        500,
        6,
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Training-Test"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    assert len(runs) == 1

    run = runs.iloc[0]

    assert (
        run["params.algorithm"]
        == "Q-learning"
    )

    assert (
        run["params.environment"]
        == "Taxi-v4"
    )

    assert (
        run["params.learning_rate"]
        == "0.1"
    )

    assert (
        run["params.discount_factor"]
        == "0.99"
    )

    assert (
        run["params.epsilon_start"]
        == "1.0"
    )

    assert (
        run["params.epsilon_min"]
        == "0.01"
    )

    assert (
        run["params.epsilon_decay"]
        == "0.995"
    )

    assert (
        run["params.episodes"]
        == "2"
    )

    assert (
        run["params.max_steps"]
        == "20"
    )

    assert (
        run["params.seed"]
        == "42"
    )

    env.close()

def test_tracked_training_logs_summary_metrics(
    tmp_path,
):

    # tracking_uri = (
    #     tmp_path / "mlruns"
    # ).as_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(
        tracking_uri
    )

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42,
    )

    train_with_mlflow(
        env=env,
        agent=agent,
        episodes=5,
        max_steps=20,
        seed=42,
        run_name="summary-metrics-test",
        experiment_name="Taxi-RL-Summary-Test",
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Summary-Test"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    assert len(runs) == 1

    run = runs.iloc[0]

    assert (
        run["metrics.average_reward"]
        is not None
    )

    assert (
        run["metrics.average_steps"]
        is not None
    )

    assert (
        run["metrics.success_rate"]
        is not None
    )

    assert (
        run["metrics.episode_count"]
        == 5
    )

    assert (
        run["metrics.final_epsilon"]
        is not None
    )

    env.close()

def test_tracked_training_logs_q_table_artifact(
    tmp_path,
):

    # tracking_uri = (
    #     tmp_path / "mlruns"
    # ).as_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    

    mlflow.set_tracking_uri(
        tracking_uri
    )

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42,
    )

    train_with_mlflow(
        env=env,
        agent=agent,
        episodes=2,
        max_steps=20,
        seed=42,
        run_name="q-table-artifact-test",
        experiment_name="Taxi-RL-Artifact-Test",
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Artifact-Test"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    assert len(runs) == 1

    run_id = runs.iloc[0]["run_id"]

    client = mlflow.tracking.MlflowClient()

    artifacts = client.list_artifacts(
        run_id,
        path="model",
    )

    artifact_names = {
        artifact.path
        for artifact in artifacts
    }

    assert (
        "model/q_table.npy"
        in artifact_names
    )

    assert (
        "model/q_table_metadata.json"
        in artifact_names
    )

    env.close()

def test_q_table_artifact_can_be_downloaded(
    tmp_path,
):

    # tracking_uri = (
    #     tmp_path / "mlruns"
    # ).as_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(
        tracking_uri
    )

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    train_with_mlflow(
        env=env,
        agent=agent,
        episodes=2,
        max_steps=20,
        seed=42,
        run_name="q-table-download-test",
        experiment_name="Taxi-RL-Artifact-Download-Test",
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Artifact-Download-Test"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    run_id = runs.iloc[0]["run_id"]

    downloaded_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model/q_table.npy",
    )

    loaded_q_table = np.load(
        downloaded_path
    )

    assert loaded_q_table.shape == (
        500,
        6,
    )

    assert loaded_q_table.dtype == np.float64

    env.close()

def test_tracked_training_logs_learning_curve(
    tmp_path,
):

    # tracking_uri = (
    #     tmp_path / "mlruns"
    # ).as_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(
        tracking_uri
    )

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    train_with_mlflow(
        env=env,
        agent=agent,
        episodes=10,
        max_steps=20,
        seed=42,
        run_name="learning-curve-test",
        experiment_name="Taxi-RL-Learning-Curve-Test",
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Learning-Curve-Test"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    assert len(runs) == 1

    run_id = runs.iloc[0]["run_id"]

    client = mlflow.tracking.MlflowClient()

    artifacts = client.list_artifacts(
        run_id,
        path="plots",
    )

    artifact_names = {
        artifact.path
        for artifact in artifacts
    }

    assert (
        "plots/learning_curve.png"
        in artifact_names
    )

    env.close()