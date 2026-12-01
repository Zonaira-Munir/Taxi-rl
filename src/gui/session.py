from dataclasses import dataclass


@dataclass
class StepResult:
    episode: int
    step: int
    state: int
    action: int
    reward: float
    next_state: int
    terminated: bool
    truncated: bool
    epsilon: float
    episode_reward: float
    episode_steps: int


class TrainingSession:

    def __init__(
        self,
        env,
        agent,
        max_steps=200,
        seed=42,
    ):
        self.env = env
        self.agent = agent
        self.max_steps = max_steps
        self.seed = seed

        # Episode numbering starts at 0 because
        # this is the convention already used by the tests.
        self.episode = 0

        self.step_number = 0
        self.episode_steps = 0
        self.episode_reward = 0.0

        self.state, _ = self.env.reset(
            seed=self.seed
        )

    def step(self):

        # -------------------------------------------------
        # Select action using the Q-learning agent
        # -------------------------------------------------

        action = self.agent.choose_action(
            self.state
        )

        # -------------------------------------------------
        # Interact with Taxi-v4
        # -------------------------------------------------

        next_state, reward, terminated, truncated, _ = (
            self.env.step(action)
        )

        # -------------------------------------------------
        # Update Q-table
        # -------------------------------------------------

        self.agent.update(
            self.state,
            action,
            reward,
            next_state,
            terminated,
        )

        # -------------------------------------------------
        # Update session state
        # -------------------------------------------------

        self.state = next_state

        self.step_number += 1
        self.episode_steps += 1
        self.episode_reward += reward

        # -------------------------------------------------
        # Enforce maximum episode length
        # -------------------------------------------------

        if self.episode_steps >= self.max_steps:

            truncated = True

        # -------------------------------------------------
        # Create result object
        # -------------------------------------------------

        result = StepResult(
            episode=self.episode,
            step=self.step_number,
            state=self.state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated,
            truncated=truncated,
            epsilon=self.agent.epsilon,
            episode_reward=self.episode_reward,
            episode_steps=self.episode_steps,
        )

        # -------------------------------------------------
        # Start a new episode after termination
        # -------------------------------------------------

        if terminated or truncated:

            self.episode += 1

            self.step_number = 0
            self.episode_steps = 0
            self.episode_reward = 0.0

            self.state, _ = self.env.reset(
                seed=self.seed + self.episode
            )

        return result

    def reset(self):

        self.episode = 0
        self.step_number = 0
        self.episode_steps = 0
        self.episode_reward = 0.0

        self.state, _ = self.env.reset(
            seed=self.seed
        )

        return self.state

    def close(self):

        self.env.close()