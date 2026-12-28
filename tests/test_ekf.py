import numpy as np

from perception_under_uncertainty.state_estimation.ekf import (
    measurement_jacobian,
    predict,
    update,
)
from perception_under_uncertainty.state_estimation.sensors import (
    measurement_covariance,
    measurement_model,
)


def test_prediction_at_equilibrium():
    state = np.array([0.0, 0.0])
    covariance = np.eye(2)
    process_noise = np.zeros((2, 2))

    predicted_state, predicted_covariance = predict(
        state,
        covariance,
        process_noise,
        dt=0.02,
    )

    np.testing.assert_allclose(predicted_state, state)

    assert predicted_covariance.shape == (2, 2)


def test_measurement_jacobian():
    state = np.array([np.pi / 3, 2.0])

    np.testing.assert_allclose(
        measurement_jacobian(state),
        [[0.5, 0.0], [0.0, 1.0]],
    )


def test_update_with_zero_innovation():
    state = np.array([0.5, 1.0])
    covariance = np.eye(2)

    # Measurement agrees exactly with the predicted state.
    measurement = measurement_model(state)

    updated_state, updated_covariance = update(
        state,
        covariance,
        measurement,
        measurement_covariance(),
    )

    # No correction to the state should be necessary.
    np.testing.assert_allclose(updated_state, state)

    # But the additional evidence should reduce uncertainty.
    assert np.all(np.diag(updated_covariance) < np.diag(covariance))
