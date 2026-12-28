import numpy as np

from perception_under_uncertainty.state_estimation.metrics import (
    normalised_squared_error,
    root_mean_squared_error,
    uncertainty_coverage,
)


def test_rmse():
    estimated = np.array([[1.0], [3.0]])
    truth = np.array([[0.0], [2.0]])

    np.testing.assert_allclose(
        root_mean_squared_error(estimated, truth),
        [1.0],
    )


def test_uncertainty_coverage():
    coverage = uncertainty_coverage(
        np.array([0.0, 0.0]),
        np.array([0.0, 3.0]),
        np.array([1.0, 1.0]),
    )

    assert coverage == 0.5


def test_normalised_squared_error():
    error = np.array([1.0, 2.0])
    covariance = np.eye(2)

    assert normalised_squared_error(error, covariance) == 5.0


def test_correlated_covariance():
    error = np.array([1.0, 1.0])
    covariance = np.array(
        [
            [2.0, 1.0],
            [1.0, 2.0],
        ]
    )

    np.testing.assert_allclose(
        normalised_squared_error(error, covariance),
        2 / 3,
    )
