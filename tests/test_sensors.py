import numpy as np

from perception_under_uncertainty.state_estimation.sensors import (
    measurement_covariance,
    measurement_model,
    simulate_measurements,
)


def test_measurement_model():
    state = np.array([np.pi / 2, 2.0])

    measurement = measurement_model(state)

    np.testing.assert_allclose(
        measurement,
        [1.0, 2.0],
    )


def test_noise_free_measurements():
    true_states = np.array(
        [
            [0.0, 1.0],
            [np.pi / 2, 2.0],
        ]
    )

    measurements = simulate_measurements(
        true_states,
        optical_noise_std=0.0,
        gyroscope_noise_std=0.0,
    )

    np.testing.assert_allclose(
        measurements,
        [[0.0, 1.0], [1.0, 2.0]],
    )


def test_measurement_reproducibility():
    true_states = np.zeros((100, 2))

    first = simulate_measurements(true_states, seed=42)
    second = simulate_measurements(true_states, seed=42)

    np.testing.assert_array_equal(first, second)


def test_measurement_covariance():
    R = measurement_covariance()

    np.testing.assert_allclose(
        R,
        [
            [0.035**2, 0.0],
            [0.0, 0.09**2],
        ],
    )
