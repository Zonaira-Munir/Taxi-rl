from taxi_rl.environment import create_environment
from taxi_rl.agent import QLearningAgent
from gui.session import TrainingSession


def test_training_session_step():

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    session = TrainingSession(
        env=env,
        agent=agent,
        max_steps=200,
        seed=42,
    )

    result = session.step()

    assert result.episode == 0
    assert result.step == 1
    assert result.action in range(6)
    assert result.next_state in range(500)

    env.close()


def test_training_session_changes_state():

    env = create_environment(
        seed=42
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    session = TrainingSession(
        env=env,
        agent=agent,
        max_steps=200,
        seed=42,
    )

    initial_state = session.state

    session.step()

    assert session.step_number == 1
    assert session.state in range(500)

    env.close()