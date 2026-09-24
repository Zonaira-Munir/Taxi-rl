import numpy as np
import pytest
from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import create_environment

@pytest.fixture
def agent():
    return QLearningAgent(
        state_size=500,
        action_size=6,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42,
    )


def test_q_table_shape(agent):
    assert agent.q_table.shape == (500, 6)


def test_q_table_initially_zero(agent):
    assert np.all(agent.q_table == 0)


def test_action_is_valid(agent):
    action = agent.choose_action(0)
    assert 0 <= action < 6


def test_q_values_are_returned(agent):
    q_values = agent.get_q_values(0)
    assert q_values.shape == (6,)


def test_q_value_updates(agent):
    agent.update(
        state=0,
        action=1,
        reward=10,
        next_state=1,
        terminated=False,
    )

    assert agent.q_table[0, 1] != 0


def test_terminal_update(agent):
    agent.update(
        state=0,
        action=1,
        reward=10,
        next_state=1,
        terminated=True,
    )

    assert agent.q_table[0, 1] == pytest.approx(1.0)


def test_epsilon_decay(agent):
    initial_epsilon = agent.epsilon
    agent.decay_epsilon()
    assert agent.epsilon < initial_epsilon


def test_epsilon_does_not_go_below_minimum(agent):
    agent.epsilon = agent.epsilon_min
    agent.decay_epsilon()
    assert agent.epsilon == agent.epsilon_min


def test_invalid_state(agent):
    with pytest.raises(ValueError):
        agent.choose_action(500)


def test_invalid_action(agent):
    with pytest.raises(ValueError):
        agent.update(
            state=0,
            action=6,
            reward=1,
            next_state=0,
            terminated=False,
        )


def test_agent_can_interact_with_taxi():

    env = create_environment(seed=42)

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        seed=42,
    )

    state, _ = env.reset()

    action = agent.choose_action(state)

    next_state, reward, terminated, truncated, _ = env.step(action)

    agent.update(
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        terminated=terminated,
    )

    assert 0 <= next_state < 500
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)

    env.close()