import numpy as np
import pytest
from taxi_rl.evaluation import validate_q_table
from taxi_rl.environment import create_environment
from taxi_rl.evaluation import (
    evaluate_q_table,
    evaluate_random_policy,
)


def test_q_learning_evaluation():

    env = create_environment(seed=42)

    q_table = np.zeros(
        (
            env.observation_space.n,
            env.action_space.n,
        )
    )

    result = evaluate_q_table(
        env=env,
        q_table=q_table,
        episodes=5,
        max_steps=20,
        seed=42,
    )

    env.close()

    assert result.episode_count == 5
    assert len(result.rewards) == 5
    assert len(result.steps) == 5
    assert len(result.successes) == 5


def test_random_policy_evaluation():

    env = create_environment(seed=42)

    result = evaluate_random_policy(
        env=env,
        episodes=5,
        max_steps=20,
        seed=42,
    )

    env.close()

    assert result.episode_count == 5
    assert len(result.rewards) == 5
    assert len(result.steps) == 5
    assert len(result.successes) == 5


def test_evaluation_does_not_modify_q_table():

    env = create_environment(seed=42)

    rng = np.random.default_rng(42)

    q_table = rng.normal(
        size=(
            env.observation_space.n,
            env.action_space.n,
        )
    )

    original_q_table = q_table.copy()

    evaluate_q_table(
        env=env,
        q_table=q_table,
        episodes=5,
        max_steps=20,
        seed=42,
    )

    env.close()

    assert np.array_equal(
        q_table,
        original_q_table,
    )


def test_q_learning_evaluation_metrics_are_valid():

    env = create_environment(seed=42)

    q_table = np.zeros(
        (
            env.observation_space.n,
            env.action_space.n,
        )
    )

    result = evaluate_q_table(
        env=env,
        q_table=q_table,
        episodes=5,
        max_steps=20,
        seed=42,
    )

    env.close()

    assert np.isfinite(result.average_reward)
    assert np.isfinite(result.average_steps)

    assert 0 <= result.success_rate <= 1

def test_invalid_q_table_shape():

    with pytest.raises(ValueError):

        validate_q_table(
            q_table=np.zeros((10, 10)),
            state_size=500,
            action_size=6,
        )


def test_q_table_with_nan_is_rejected():

    q_table = np.zeros((500, 6))

    q_table[0, 0] = np.nan

    with pytest.raises(ValueError):

        validate_q_table(
            q_table=q_table,
            state_size=500,
            action_size=6,
        )