from __future__ import annotations
from dataclasses import dataclass
import gymnasium as gym
from taxi_rl.agent import QLearningAgent
from taxi_rl.metrics import TrainingMetrics


@dataclass
class TrainingResult:

    q_table: object
    metrics: TrainingMetrics


def train_agent(
    env: gym.Env,
    agent: QLearningAgent,
    episodes: int,
    max_steps: int | None = None,
    log_interval: int = 100,
    ) -> TrainingResult:
    """Train a Q-learning agent."""

    metrics = TrainingMetrics()

    for episode in range(1, episodes + 1):

        state, _ = env.reset()

        episode_reward = 0.0
        episode_steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            if (
                max_steps is not None
                and episode_steps >= max_steps
            ):
                break

            action = agent.choose_action(state)

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            agent.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=terminated,
            )

            state = next_state

            episode_reward += reward
            episode_steps += 1

        agent.decay_epsilon()

        success = terminated

        metrics.record(
            reward=episode_reward,
            steps=episode_steps,
            epsilon=agent.epsilon,
            success=success,
        )

        if episode % log_interval == 0:

            print(
                f"Episode {episode:>6} | "
                f"Reward: {episode_reward:>6.1f} | "
                f"Steps: {episode_steps:>3} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    return TrainingResult(
        q_table=agent.q_table.copy(),
        metrics=metrics,
    )