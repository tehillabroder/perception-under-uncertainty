"""
UKF uses sigma points to represent the distribution of possible states,
rather than approximating the nonlinear function with Jacobians.

My next research question is whether this alternative approach produces more
accurate and better-calibrated estimates on exactly the same lab sensor data.

I will reuse the existing simulation, sensor measurements and evaluation methodology.
The only experimental variable should initially be the filtering algorithm itself.
"""

import numpy as np

from perception_under_uncertainty.state_estimation.ekf import (
    state_transition,
)
from perception_under_uncertainty.state_estimation.sensors import (
    measurement_model,
)


def sigma_points(state, covariance):
    state_dimension = len(state)

    # Cholesky decomposition determines the spread and
    # direction of the points around the estimated state.
    # Important because it accounts for correlations between state variables,
    # rather than treating their uncertainties independently.
    offsets = np.linalg.cholesky(state_dimension * covariance)

    points = np.vstack(
        [
            state,
            state + offsets.T,
            state - offsets.T,
        ]
    )

    # weights for reconstructing the estimated mean
    mean_weights = np.full(
        2 * state_dimension + 1,
        1 / (2 * state_dimension),
    )

    mean_weights[0] = 0.0

    # weights for reconstructing the covariance
    covariance_weights = mean_weights.copy()
    covariance_weights[0] = 2.0

    return points, mean_weights, covariance_weights


# unscented transform allows us to reconstruct a distribution after its
# representative points have passed through a nonlinear function
def unscented_transform(
    points,
    mean_weights,
    covariance_weights,
):
    mean = mean_weights @ points
    deviations = points - mean

    covariance = (deviations.T * covariance_weights) @ deviations

    return mean, covariance


# UKF propagates five representative states through the nonlinear model,
# unlike EKF which propagates one state estimate and uses a Jacobian
def predict(state, covariance, process_noise, dt):
    points, mean_weights, covariance_weights = sigma_points(
        state,
        covariance,
    )

    # Propagate every sigma point through the nonlinear
    # physical model
    predicted_points = np.array([state_transition(point, dt) for point in points])

    predicted_state, predicted_covariance = unscented_transform(
        predicted_points,
        mean_weights,
        covariance_weights,
    )
    predicted_covariance += process_noise

    return predicted_state, predicted_covariance


# ukf correction
def update(state, covariance, measurement, measurement_noise):
    points, mean_weights, covariance_weights = sigma_points(
        state,
        covariance,
    )

    measurement_points = np.array([measurement_model(point) for point in points])

    predicted_measurement, innovation_covariance = unscented_transform(
        measurement_points,
        mean_weights,
        covariance_weights,
    )

    innovation_covariance += measurement_noise

    state_deviations = points - state

    measurement_deviations = measurement_points - predicted_measurement

    # Describe the relationship between uncertainty in
    # the physical state and uncertainty in measurements
    cross_covariance = (state_deviations.T * covariance_weights) @ measurement_deviations

    kalman_gain = np.linalg.solve(
        innovation_covariance,
        cross_covariance.T,
    ).T

    innovation = measurement - predicted_measurement

    updated_state = state + kalman_gain @ innovation

    updated_covariance = covariance - kalman_gain @ innovation_covariance @ kalman_gain.T

    # Preserve symmetry against floating-point errors.
    updated_covariance = (updated_covariance + updated_covariance.T) / 2

    return updated_state, updated_covariance
