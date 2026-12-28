import numpy as np

from perception_under_uncertainty.state_estimation.ukf import (
    predict,
    sigma_points,
    unscented_transform,
    update,
)


def test_sigma_point_count():
    state = np.array([0.5, 1.0])
    covariance = np.eye(2)

    points, _, _ = sigma_points(state, covariance)

    assert points.shape == (5, 2)


def test_reconstruct_mean_and_covariance():
    state = np.array([0.5, 1.0])

    covariance = np.array(
        [
            [0.4, 0.1],
            [0.1, 0.2],
        ]
    )

    points, mean_weights, covariance_weights = sigma_points(
        state,
        covariance,
    )

    reconstructed_state, reconstructed_covariance = unscented_transform(
        points,
        mean_weights,
        covariance_weights,
    )

    np.testing.assert_allclose(
        reconstructed_state,
        state,
    )

    np.testing.assert_allclose(
        reconstructed_covariance,
        covariance,
    )


def test_prediction_at_equilibrium():
    state = np.zeros(2)
    covariance = np.eye(2)
    process_noise = np.zeros((2, 2))

    predicted_state, _ = predict(
        state,
        covariance,
        process_noise,
        dt=0.02,
    )

    np.testing.assert_allclose(
        predicted_state,
        state,
        atol=1e-12,
    )


def test_update_preserves_valid_covariance():
    state = np.zeros(2)
    covariance = np.eye(2)
    measurement = np.zeros(2)
    measurement_noise = np.eye(2) * 0.01

    _, updated_covariance = update(
        state,
        covariance,
        measurement,
        measurement_noise,
    )

    np.testing.assert_allclose(
        updated_covariance,
        updated_covariance.T,
    )

    assert np.all(np.linalg.eigvalsh(updated_covariance) > 0)
