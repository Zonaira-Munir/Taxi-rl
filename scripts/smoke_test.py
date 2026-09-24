from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import (
    create_environment,
    validate_environment,
)


def main():

    env = create_environment(seed=42)

    validate_environment(env)

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    state, _ = env.reset()

    print("Environment:", "Taxi-v4")
    print("State:", state)
    print("Q-table shape:", agent.q_table.shape)
    print("Epsilon:", agent.epsilon)

    action = agent.choose_action(state)

    print("Selected action:", action)

    next_state, reward, terminated, truncated, _ = env.step(action)

    print("Next state:", next_state)
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    agent.update(
        state,
        action,
        reward,
        next_state,
        terminated,
    )

    print(
        "Updated Q-value:",
        agent.q_table[state, action],
    )

    env.close()


if __name__ == "__main__":
    main()