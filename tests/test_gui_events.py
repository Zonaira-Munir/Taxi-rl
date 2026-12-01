from gui.events import InteractionEvent


def test_interaction_event():

    event = InteractionEvent(
        episode=1,
        step=1,
        state=10,
        action=2,
        reward=-1,
        next_state=11,
        epsilon=0.9,
        episode_reward=-1,
        episode_steps=1,
        terminated=False,
        truncated=False,
    )

    assert event.episode == 1
    assert event.step == 1
    assert event.state == 10
    assert event.action == 2
    assert event.reward == -1
    assert event.next_state == 11