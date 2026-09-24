import gymnasium as gym

from taxi_rl.environment import (
    create_environment,
    get_environment_info,
    validate_environment,
)


def test_environment_is_created():

    env = create_environment()

    assert isinstance(env, gym.Env)

    env.close()


def test_taxi_environment_dimensions():

    env = create_environment()

    validate_environment(env)

    assert env.observation_space.n == 500
    assert env.action_space.n == 6

    env.close()


def test_environment_reset():

    env = create_environment(seed=42)

    state, info = env.reset()

    assert isinstance(state, int)
    assert isinstance(info, dict)

    env.close()


def test_environment_metadata():

    env = create_environment()

    metadata = get_environment_info(env)

    assert metadata["environment"] == "Taxi-v4"
    assert metadata["observation_space"] == 500
    assert metadata["action_space"] == 6

    env.close()