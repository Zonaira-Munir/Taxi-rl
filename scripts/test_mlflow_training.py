import gymnasium as gym

from taxi_rl.agent import QLearningAgent
from mlops.training import train_with_mlflow


def main():

    env = gym.make(
        "Taxi-v4"
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42,
    )

    result = train_with_mlflow(
        env=env,
        agent=agent,
        episodes=100,
        max_steps=200,
        seed=42,
        run_name="real-training-test",
        experiment_name="Taxi-Route-Optimization",
    )

    print(
        "Training completed."
    )

    print(
        "Q-table shape:",
        result.q_table.shape,
    )

    env.close()


if __name__ == "__main__":
    main()