from __future__ import annotations

import time

import streamlit as st


SPEEDS = {
    "Slow": 0.50,
    "Normal": 0.20,
    "Fast": 0.05,
    "Instant": 0.0,
}


def get_delay(
    speed: str,
) -> float:

    return SPEEDS.get(
        speed,
        SPEEDS["Normal"],
    )