import time

import pandas as pd
import streamlit as st

from taxi_rl.config import load_config
from taxi_rl.agent import QLearningAgent
from taxi_rl.environment import create_environment
from gui.animation import get_delay
from gui.controller import execute_step, run_episode
from gui.events import to_event
from gui.session import TrainingSession
from gui.visualisation import (
    ACTION_NAMES,
    create_taxi_grid,
    get_q_values,
    state_description,
)


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Taxi Route Optimization with Reinforcement Learning",
    page_icon="🚕",
    layout="wide",
)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

CONFIG_PATH = "configs/config.yaml"
config = load_config(CONFIG_PATH)


# ---------------------------------------------------------
# Session-state initialization
# ---------------------------------------------------------

if "training_session" not in st.session_state:
    st.session_state.training_session = None

if "events" not in st.session_state:
    st.session_state.events = []

if "episode_history" not in st.session_state:
    st.session_state.episode_history = []

if "last_event" not in st.session_state:
    st.session_state.last_event = None


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.title("RL Experiment Controls")

target_episodes = st.sidebar.number_input(
    "Target episodes",
    min_value=1,
    max_value=10000,
    value=100,
    step=10,
)

learning_rate = st.sidebar.slider(
    "Learning rate",
    min_value=0.01,
    max_value=1.0,
    value=float(config["agent"]["learning_rate"]),
    step=0.01,
)

discount_factor = st.sidebar.slider(
    "Discount factor",
    min_value=0.0,
    max_value=1.0,
    value=float(config["agent"]["discount_factor"]),
    step=0.01,
)

epsilon_start = st.sidebar.slider(
    "Epsilon start",
    min_value=0.0,
    max_value=1.0,
    value=float(config["exploration"]["epsilon_start"]),
    step=0.01,
)

epsilon_decay = st.sidebar.slider(
    "Epsilon decay",
    min_value=0.90,
    max_value=1.0,
    value=float(config["exploration"]["epsilon_decay"]),
    step=0.001,
)

epsilon_min = st.sidebar.slider(
    "Epsilon minimum",
    min_value=0.0,
    max_value=1.0,
    value=float(config["exploration"]["epsilon_min"]),
    step=0.01,
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999999,
    value=int(config["reproducibility"]["seed"]),
    step=1,
)

max_steps = st.sidebar.number_input(
    "Maximum steps per episode",
    min_value=1,
    max_value=1000,
    value=int(config["environment"]["max_steps"]),
    step=1,
)

animation_speed = st.sidebar.selectbox(
    "Animation speed",
    options=["Slow", "Normal", "Fast", "Instant"],
    index=1,
)


# ---------------------------------------------------------
# Main title
# ---------------------------------------------------------

st.title("🚕 Taxi Route Optimization with Reinforcement Learning")

st.markdown(
    """
    Interactive Taxi-v4 reinforcement learning environment using
    **Q-learning** and an **epsilon-greedy exploration policy**.
    """
)


# ---------------------------------------------------------
# Experiment controls
# ---------------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    start_experiment = st.button(
        "🚀 Start New Experiment",
        use_container_width=True,
    )

with col2:
    reset_experiment = st.button(
        "🔄 Reset",
        use_container_width=True,
    )

with col3:
    clear_history = st.button(
        "🗑 Clear History",
        use_container_width=True,
    )


# ---------------------------------------------------------
# Start experiment
# ---------------------------------------------------------

if start_experiment:

    env = create_environment(
        seed=seed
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

    st.session_state.training_session = TrainingSession(
        env=env,
        agent=agent,
        max_steps=max_steps,
        seed=seed,
    )

    st.session_state.events = []
    st.session_state.episode_history = []
    st.session_state.last_event = None

    st.success(
        "New RL experiment started."
    )


# ---------------------------------------------------------
# Reset experiment
# ---------------------------------------------------------

if reset_experiment:

    if st.session_state.training_session is not None:
        st.session_state.training_session.close()

    st.session_state.training_session = None
    st.session_state.events = []
    st.session_state.episode_history = []
    st.session_state.last_event = None

    st.rerun()


# ---------------------------------------------------------
# Clear history
# ---------------------------------------------------------

if clear_history:

    st.session_state.events = []
    st.session_state.episode_history = []
    st.session_state.last_event = None

    st.rerun()


# ---------------------------------------------------------
# Check whether an experiment exists
# ---------------------------------------------------------

session = st.session_state.training_session

if session is None:

    st.info(
        "Click **Start New Experiment** to create a Taxi-v4 "
        "reinforcement learning session."
    )

    st.stop()


# ---------------------------------------------------------
# Step controls
# ---------------------------------------------------------

st.subheader("Training Controls")

control1, control2 = st.columns(2)

with control1:

    execute_one_step = st.button(
        "▶ Execute Step",
        use_container_width=True,
    )

with control2:

    execute_episode = st.button(
        "⏩ Run Episode",
        use_container_width=True,
    )


# ---------------------------------------------------------
# Execute one RL step
# ---------------------------------------------------------

if execute_one_step:

    result = execute_step(session)

    event = to_event(result)

    st.session_state.events.append(event)
    st.session_state.last_event = event

    if result.terminated or result.truncated:

        st.session_state.episode_history.append(
            {
                "episode": result.episode,
                "reward": result.episode_reward,
                "steps": result.episode_steps,
            }
        )

    time.sleep(get_delay(animation_speed))

    st.rerun()


# ---------------------------------------------------------
# Execute complete episode
# ---------------------------------------------------------

if execute_episode:

    results = run_episode(session)

    for result in results:

        event = to_event(result)

        st.session_state.events.append(event)
        st.session_state.last_event = event

    if results:

        final_result = results[-1]

        st.session_state.episode_history.append(
            {
                "episode": final_result.episode,
                "reward": final_result.episode_reward,
                "steps": final_result.episode_steps,
            }
        )

    st.rerun()


# ---------------------------------------------------------
# Current state
# ---------------------------------------------------------

last_event = st.session_state.last_event

if last_event is None:

    st.info(
        "The experiment is ready. Click **Execute Step** "
        "or **Run Episode**."
    )

    st.stop()


# ---------------------------------------------------------
# Live metrics
# ---------------------------------------------------------

st.subheader("Live RL State")

metric1, metric2, metric3, metric4, metric5 = st.columns(5)

metric1.metric(
    "Episode",
    last_event.episode,
)

metric2.metric(
    "Step",
    last_event.step,
)

metric3.metric(
    "State",
    last_event.state,
)

metric4.metric(
    "Reward",
    last_event.reward,
)

metric5.metric(
    "Epsilon",
    f"{last_event.epsilon:.4f}",
)


# ---------------------------------------------------------
# Environment + state information
# ---------------------------------------------------------

# left, right = st.columns([1.5, 0.5])



st.subheader("Taxi-v4 Environment")

frame = create_taxi_grid(
    session.env,
    last_event.next_state,)

st.image(
    frame,
    caption="Gymnasium Taxi-v4 Environment",
    use_container_width=False,
)

st.subheader("Current Interaction")

st.write(
    state_description(
        session.env,
        last_event.state,
        )
)

st.write(
    f"**Action:** {ACTION_NAMES.get(last_event.action, 'Unknown')}"
)

st.write(
    f"**Reward:** {last_event.reward}"
)

st.write(
    f"**Next state:** {last_event.next_state}"
)

st.write(
    f"**Episode reward:** {last_event.episode_reward}"
)

st.write(
    f"**Episode steps:** {last_event.episode_steps}"
)


# ---------------------------------------------------------
# Q-values
# ---------------------------------------------------------

st.subheader("Q-values for Current State")

q_values = get_q_values(
    session.agent,
    last_event.state,
)

q_df = pd.DataFrame(
    list(q_values.items()),
    columns=["Action", "Q-value"],
)

st.bar_chart(
    q_df.set_index("Action")
)


# ---------------------------------------------------------
# Episode history
# ---------------------------------------------------------

if st.session_state.episode_history:

    st.subheader("Learning Progress")

    history_df = pd.DataFrame(
        st.session_state.episode_history
    )

    history_df["rolling_reward"] = (
        history_df["reward"]
        .rolling(
            window=20,
            min_periods=1,
        )
        .mean()
    )

    st.line_chart(
        history_df.set_index("episode")[
            ["reward", "rolling_reward"]
        ]
    )

    st.subheader("Steps per Episode")

    st.line_chart(
        history_df.set_index("episode")[
            ["steps"]
        ]
    )


# ---------------------------------------------------------
# Interaction log
# ---------------------------------------------------------

st.subheader("Recent Interaction Log")

if st.session_state.events:

    log_data = []

    for event in st.session_state.events[-20:]:

        log_data.append(
            {
                "Episode": event.episode,
                "Step": event.step,
                "State": event.state,
                "Action": ACTION_NAMES.get(
                    event.action,
                    "Unknown",
                ),
                "Reward": event.reward,
                "Next State": event.next_state,
                "Epsilon": round(
                    event.epsilon,
                    4,
                ),
            }
        )

    log_df = pd.DataFrame(log_data)

    st.dataframe(
        log_df,
        use_container_width=True,
        hide_index=True,
    )