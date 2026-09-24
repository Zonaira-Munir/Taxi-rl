from __future__ import annotations

import gymnasium as gym


EXPECTED_STATE_COUNT = 500
EXPECTED_ACTION_COUNT = 6


def create_environment(
    env_name: str = "Taxi-v4",
    seed: int | None = None,
) -> gym.Env:
    """Create and optionally seed the Taxi environment."""

    env = gym.make(env_name)

    if seed is not None:
        env.reset(seed=seed)

    return env


def validate_environment(env: gym.Env) -> None:
    """Validate that the environment matches Taxi-v4 expectations."""

    if env.observation_space.n != EXPECTED_STATE_COUNT:
        raise ValueError(
            "Unexpected observation space: "
            f"{env.observation_space.n}. "
            f"Expected {EXPECTED_STATE_COUNT}."
        )

    if env.action_space.n != EXPECTED_ACTION_COUNT:
        raise ValueError(
            "Unexpected action space: "
            f"{env.action_space.n}. "
            f"Expected {EXPECTED_ACTION_COUNT}."
        )


def get_environment_info(env: gym.Env) -> dict:
    """Return useful environment metadata."""

    return {
        "observation_space": env.observation_space.n,
        "action_space": env.action_space.n,
        "environment": "Taxi-v4",
    }