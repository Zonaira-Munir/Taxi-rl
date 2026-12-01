import numpy as np

from mlops.training import train_with_mlflow
from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import create_environment
from taxi_rl.training import train_agent
import mlflow


def test_training_runs():

    env = create_environment(seed=42)

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    result = train_agent(
        env=env,
        agent=agent,
        episodes=5,
        max_steps=200,
        log_interval=5,
    )

    env.close()

    assert result.q_table.shape == (500, 6)
    assert result.metrics.episode_count == 5
    assert len(result.metrics.rewards) == 5
    assert len(result.metrics.steps) == 5
    assert len(result.metrics.epsilons) == 5


def test_training_changes_q_table():

    env = create_environment(seed=42)

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    initial_q_table = agent.q_table.copy()

    result = train_agent(
        env=env,
        agent=agent,
        episodes=10,
        max_steps=200,
        log_interval=10,
    )

    env.close()

    assert not np.array_equal(
        initial_q_table,
        result.q_table,
    )


def test_training_metrics_are_valid():

    env = create_environment(seed=42)

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    result = train_agent(
        env=env,
        agent=agent,
        episodes=10,
        max_steps=200,
        log_interval=10,
    )

    env.close()

    assert np.isfinite(
        result.metrics.average_reward
    )

    assert np.isfinite(
        result.metrics.average_steps
    )

    assert 0 <= result.metrics.success_rate <= 1

def test_tracked_training_logs_episode_metrics(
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
        run_name="episode-metrics-test",
        experiment_name="Taxi-RL-Metrics-Test",
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-RL-Metrics-Test"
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
        run["metrics.episode_reward"]
        is not None
    )

    assert (
        run["metrics.episode_steps"]
        is not None
    )

    assert (
        run["metrics.epsilon"]
        is not None
    )

    assert (
        run["metrics.success"]
        is not None
    )

    env.close()