import numpy as np

from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import create_environment
from taxi_rl.training import train_agent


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