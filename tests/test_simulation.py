import numpy as np

from perception_under_uncertainty.state_estimation.simulation import (
    rotational_dynamics,
    simulate_ground_truth,
)


def test_stationary_equilibrium():
    state = np.array([0.0, 0.0])

    state_derivative = rotational_dynamics(0.0, state)

    np.testing.assert_allclose(
        state_derivative,
        [0.0, 0.0],
    )


def test_ground_truth_shape():
    timestamps, states = simulate_ground_truth()

    assert timestamps.shape == (501,)
    assert states.shape == (501, 2)

    np.testing.assert_allclose(
        states[0],
        [1.0, 0.0],
    )

    assert np.all(np.isfinite(states))
