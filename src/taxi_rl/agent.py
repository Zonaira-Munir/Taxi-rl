from __future__ import annotations
import numpy as np


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ) -> None:

        if state_size <= 0:
            raise ValueError("state_size must be positive.")

        if action_size <= 0:
            raise ValueError("action_size must be positive.")

        if not 0 < learning_rate <= 1:
            raise ValueError(
                "learning_rate must be greater than 0 and at most 1."
            )

        if not 0 <= discount_factor <= 1:
            raise ValueError(
                "discount_factor must be between 0 and 1."
            )

        if not 0 <= epsilon <= 1:
            raise ValueError(
                "epsilon must be between 0 and 1."
            )

        if not 0 <= epsilon_min <= 1:
            raise ValueError(
                "epsilon_min must be between 0 and 1."
            )

        if not 0 < epsilon_decay <= 1:
            raise ValueError(
                "epsilon_decay must be greater than 0 and at most 1."
            )

        self.state_size = state_size
        self.action_size = action_size

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        self.q_table = np.zeros(
            (state_size, action_size),
            dtype=np.float64,
        )

    def choose_action(self, state: int) -> int:
        """Choose an action using epsilon-greedy exploration."""

        if not 0 <= state < self.state_size:
            raise ValueError(f"Invalid state: {state}")

        # Exploration
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_size))

        # Exploitation
        return int(np.argmax(self.q_table[state]))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> None:
        """Update Q(s,a) using the Q-learning rule."""

        if not 0 <= state < self.state_size:
            raise ValueError(f"Invalid state: {state}")

        if not 0 <= action < self.action_size:
            raise ValueError(f"Invalid action: {action}")

        if not 0 <= next_state < self.state_size:
            raise ValueError(f"Invalid next_state: {next_state}")

        current_q = self.q_table[state, action]

        if terminated:
            target = reward
        else:
            best_next_q = np.max(self.q_table[next_state])

            target = reward + (
                self.discount_factor * best_next_q
            )

        self.q_table[state, action] = current_q + (
            self.learning_rate
            * (target - current_q)
        )

    def decay_epsilon(self) -> None:
        """Decay epsilon while respecting epsilon_min."""

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def get_q_values(self, state: int) -> np.ndarray:
        """Return all Q-values for a state."""

        if not 0 <= state < self.state_size:
            raise ValueError(f"Invalid state: {state}")

        return self.q_table[state].copy()