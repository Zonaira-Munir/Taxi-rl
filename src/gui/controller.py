from __future__ import annotations

import gymnasium as gym

from taxi_rl.agent import QLearningAgent
from gui.session import TrainingSession


def create_training_session(
    environment_name: str,
    learning_rate: float,
    discount_factor: float,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay: float,
    seed: int,
    max_steps: int,
    ):

    env = gym.make(
        environment_name
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )

    session = TrainingSession(
        env=env,
        agent=agent,
        max_steps=max_steps,
        seed=seed,
    )

    return session

def execute_step(
    session,
    ):

    return session.step()


def run_episode(
    session,
    ):

    results = []

    starting_episode = session.episode

    while True:

        result = session.step()

        results.append(result)

        if result.terminated or result.truncated:
            break

        if session.episode != starting_episode:
            break

    return results