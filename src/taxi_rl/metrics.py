from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrainingMetrics:

    rewards: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    epsilons: list[float] = field(default_factory=list)
    successes: list[bool] = field(default_factory=list)

    def record(
        self,
        reward: float,
        steps: int,
        epsilon: float,
        success: bool,
    ) -> None:

        self.rewards.append(float(reward))
        self.steps.append(int(steps))
        self.epsilons.append(float(epsilon))
        self.successes.append(bool(success))

    @property
    def episode_count(self) -> int:
        return len(self.rewards)

    @property
    def average_reward(self) -> float:
        if not self.rewards:
            return 0.0

        return float(np.mean(self.rewards))

    @property
    def average_steps(self) -> float:
        if not self.steps:
            return 0.0

        return float(np.mean(self.steps))

    @property
    def success_rate(self) -> float:
        if not self.successes:
            return 0.0

        return float(np.mean(self.successes))

    def rolling_rewards(self, window: int = 100) -> np.ndarray:

        if not self.rewards:
            return np.array([])

        rewards = np.asarray(self.rewards, dtype=float)

        if len(rewards) < window:
            return np.array([np.mean(rewards)])

        return np.convolve(
            rewards,
            np.ones(window) / window,
            mode="valid",
        )

    def rolling_steps(self, window: int = 100) -> np.ndarray:

        if not self.steps:
            return np.array([])

        steps = np.asarray(self.steps, dtype=float)

        if len(steps) < window:
            return np.array([np.mean(steps)])

        return np.convolve(
            steps,
            np.ones(window) / window,
            mode="valid",
        )

    def to_dict(self) -> dict:

        return {
            "rewards": self.rewards,
            "steps": self.steps,
            "epsilons": self.epsilons,
            "successes": self.successes,
        }