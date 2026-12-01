from __future__ import annotations

from dataclasses import dataclass, field

from gui.events import InteractionEvent


@dataclass
class GUIState:

    running: bool = False

    target_episodes: int = 100

    current_episode: int = 0

    events: list[InteractionEvent] = field(
        default_factory=list
    )

    episode_history: list[dict] = field(
        default_factory=list
    )

    total_reward: float = 0.0

    last_event: InteractionEvent | None = None

    def add_event(
        self,
        event: InteractionEvent,
        ):

        self.events.append(event)

        self.last_event = event

        if event.terminated or event.truncated:

            self.episode_history.append(
                {
                    "episode": event.episode,
                    "reward": event.episode_reward,
                    "steps": event.episode_steps,
                    "epsilon": event.epsilon,
                }
            )