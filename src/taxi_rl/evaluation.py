from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np


@dataclass
class EvaluationResult:
    rewards: list[float]
    steps: list[int]
    successes: list[bool]

    @property
    def episode_count(self) -> int:
        return len(self.rewards)

    @property
    def average_reward(self) -> float:
        if not self.rewards:
            return 0.0

        return float(np.mean(self.rewards))

    @property
    def reward_std(self) -> float:
        if not self.rewards:
            return 0.0

        return float(np.std(self.rewards))

    @property
    def min_reward(self) -> float:
        if not self.rewards:
            return 0.0

        return float(np.min(self.rewards))

    @property
    def max_reward(self) -> float:
        if not self.rewards:
            return 0.0

        return float(np.max(self.rewards))

    @property
    def average_steps(self) -> float:
        if not self.steps:
            return 0.0

        return float(np.mean(self.steps))

    @property
    def steps_std(self) -> float:
        if not self.steps:
            return 0.0

        return float(np.std(self.steps))

    @property
    def min_steps(self) -> int:
        if not self.steps:
            return 0

        return int(np.min(self.steps))

    @property
    def max_steps(self) -> int:
        if not self.steps:
            return 0

        return int(np.max(self.steps))

    @property
    def success_rate(self) -> float:
        if not self.successes:
            return 0.0

        return float(np.mean(self.successes))


def evaluate_q_table(
    env: gym.Env,
    q_table: np.ndarray,
    episodes: int = 100,
    max_steps: int | None = 200,
    seed: int | None = None,
    ) -> EvaluationResult:
    """
    Evaluate a frozen Q-table using a greedy policy.

    No Q-table updates occur during evaluation.
    """

    validate_q_table(
    q_table=q_table,
    state_size=env.observation_space.n,
    action_size=env.action_space.n,
    )

    rewards = []
    steps = []
    successes = []

    for episode in range(episodes):

        episode_seed = (
            None if seed is None else seed + episode
        )

        state, _ = env.reset(seed=episode_seed)

        total_reward = 0.0
        total_steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            if (
                max_steps is not None
                and total_steps >= max_steps
            ):
                break

            # Pure exploitation.
            action = int(np.argmax(q_table[state]))

            (
                next_state,
                reward,
                terminated,
                truncated,
                _,
            ) = env.step(action)

            state = next_state

            total_reward += reward
            total_steps += 1

        rewards.append(total_reward)
        steps.append(total_steps)

        successes.append(terminated)

    return EvaluationResult(
        rewards=rewards,
        steps=steps,
        successes=successes,
    )


def evaluate_random_policy(
    env: gym.Env,
    episodes: int = 100,
    max_steps: int | None = 200,
    seed: int | None = None,
) -> EvaluationResult:
    """Evaluate a random policy as a baseline."""

    rewards = []
    steps = []
    successes = []

    for episode in range(episodes):
        episode_seed = (
            None if seed is None else seed + episode
        )

        state, _ = env.reset(seed=episode_seed)

        if episode_seed is not None:
            env.action_space.seed(episode_seed)

        total_reward = 0.0
        total_steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):
            if (
                max_steps is not None
                and total_steps >= max_steps
            ):
                break

            action = env.action_space.sample()

            (
                next_state,
                reward,
                terminated,
                truncated,
                _,
            ) = env.step(action)

            state = next_state
            total_reward += reward
            total_steps += 1

        rewards.append(total_reward)
        steps.append(total_steps)
        successes.append(terminated)

    return EvaluationResult(
        rewards=rewards,
        steps=steps,
        successes=successes,
    )


def validate_q_table(
    q_table: np.ndarray,
    state_size: int,
    action_size: int,
    ) -> None:
    """Validate a loaded Q-table."""

    expected_shape = (
        state_size,
        action_size,
    )

    if q_table.shape != expected_shape:
        raise ValueError(
            f"Invalid Q-table shape: {q_table.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(q_table).all():
        raise ValueError(
            "Q-table contains NaN or infinite values."
        )