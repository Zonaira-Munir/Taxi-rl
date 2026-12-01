from __future__ import annotations

from dataclasses import dataclass
from gui.session import StepResult


@dataclass
class InteractionEvent:

    episode: int
    step: int

    state: int
    action: int
    reward: float
    next_state: int

    epsilon: float

    episode_reward: float
    episode_steps: int

    terminated: bool
    truncated: bool

def to_event(result: StepResult) -> InteractionEvent:

        return InteractionEvent(
        episode=result.episode,
        step=result.step,
        state=result.state,
        action=result.action,
        reward=result.reward,
        next_state=result.next_state,
        epsilon=result.epsilon,
        episode_reward=result.episode_reward,
        episode_steps=result.episode_steps,
        terminated=result.terminated,
        truncated=result.truncated,
    )