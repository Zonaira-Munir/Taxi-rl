from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

def get_taxi_frame(env):
    """Return the native Gymnasium Taxi rendering."""

    frame = env.render()

    if frame is None:
        raise RuntimeError(
            "Gymnasium did not return a rendered frame. "
            "Make sure the environment was created with "
            "render_mode='rgb_array'."
        )

    return frame

ACTION_NAMES = {
    0: "South",
    1: "North",
    2: "East",
    3: "West",
    4: "Pickup",
    5: "Dropoff",
}


def decode_taxi_state(
    env,
    state: int,
) -> dict:

    taxi_row, taxi_col, passenger, destination = (
        env.unwrapped.decode(state)
    )

    return {
        "taxi_row": taxi_row,
        "taxi_col": taxi_col,
        "passenger_location": passenger,
        "destination": destination,
    }


def action_name(action: int) -> str:

    return ACTION_NAMES.get(
        action,
        "None",
    )


def get_q_values(
    agent,
    state: int,
) -> dict:
    q_table = agent.q_table
    return {
        ACTION_NAMES[action]: float(
            q_table[state, action]
        )
        for action in range(
            q_table.shape[1]
        )
    }


def state_description(
    env,
    state: int,
) -> dict:

    info = decode_taxi_state(
        env,
        state,
    )

    passenger_names = {
        0: "R",
        1: "G",
        2: "Y",
        3: "B",
        4: "In Taxi",
    }

    destination_names = {
        0: "R",
        1: "G",
        2: "Y",
        3: "B",
    }

    return {
        "State ID": int(state),
        "Taxi Row": int(
            info["taxi_row"]
        ),
        "Taxi Column": int(
            info["taxi_col"]
        ),
        "Passenger": passenger_names[
            info["passenger_location"]
        ],
        "Destination": destination_names[
            info["destination"]
        ],
    }


def create_taxi_grid(
    env,
    state: int | None = None,
    ):
    """
    Return the native Gymnasium Taxi rendering.

    The state argument is retained for compatibility
    with the existing GUI.
    """

    frame = env.render()

    if frame is None:
        raise RuntimeError(
            "Gymnasium did not return a rendered frame. "
            "Make sure the environment was created with "
            "render_mode='rgb_array'."
        )

    return frame