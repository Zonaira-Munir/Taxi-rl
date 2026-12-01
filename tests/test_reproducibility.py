import numpy as np

from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import create_environment
from taxi_rl.training import train_agent


def run_training(seed: int):
    env = create_environment(
        # env_name="Taxi-v4",
        seed=seed,
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=seed,
    )

    try:
        result = train_agent(
            env=env,
            agent=agent,
            episodes=20,
            max_steps=200,
        )
        return result
    finally:
        env.close()


def test_training_is_reproducible_with_same_seed():
    result_1 = run_training(seed=42)
    result_2 = run_training(seed=42)

    assert np.array_equal(
        result_1.q_table,
        result_2.q_table,
    )

    assert result_1.metrics.rewards == result_2.metrics.rewards
    assert result_1.metrics.steps == result_2.metrics.steps
    assert result_1.metrics.epsilons == result_2.metrics.epsilons
    assert result_1.metrics.successes == result_2.metrics.successes