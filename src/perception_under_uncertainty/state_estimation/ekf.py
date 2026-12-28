"""
Extended Kalman Filter is similar to regular Kalman Filter.
Much of the mathematics is identical.
However, it uses curved, nonlinear functions f and h to predict the next
state and sensor measurements, then calculates local straight-line
approximations (Jacobian matrices F and H) at every step to handle the uncertainty."""

import numpy as np

from perception_under_uncertainty.state_estimation.sensors import (
    measurement_model,
)
from perception_under_uncertainty.state_estimation.simulation import (
    rotational_dynamics,
)


# using a rough approximation here instead of the simulator's more accurate integrator
# adds a bit of modelling error by design for the experiment
def state_transition(state, dt):
    # Approximate the next state using Euler integration.
    state_derivative = rotational_dynamics(0.0, state)

    return state + dt * state_derivative


# the derivative of sine is cosine
def state_jacobian(state, dt):
    angle, _ = state

    gravity = 9.81
    length = 1.0
    damping = 0.15

    # derivatives of the discrete state transition function
    return np.array(
        [
            [1.0, dt],
            [
                -dt * (gravity / length) * np.cos(angle),
                1.0 - dt * damping,
            ],
        ]
    )


def measurement_jacobian(state):
    angle, _ = state

    # Derivatives of sin (the angle) and angular velocity.
    return np.array(
        [
            [np.cos(angle), 0.0],
            [0.0, 1.0],
        ]
    )


def predict(state, covariance, process_noise, dt):
    # make the dynamics linear around the current estimate
    F = state_jacobian(state, dt)

    predicted_state = state_transition(state, dt)

    predicted_covariance = F @ covariance @ F.T + process_noise

    return predicted_state, predicted_covariance


def update(state, covariance, measurement, measurement_noise):
    predicted_measurement = measurement_model(state)

    # Difference between expected and observed measurements.
    innovation = measurement - predicted_measurement

    # linearise
    H = measurement_jacobian(state)
    innovation_covariance = H @ covariance @ H.T + measurement_noise
    kalman_gain = np.linalg.solve(
        innovation_covariance,
        H @ covariance,
    ).T

    updated_state = state + kalman_gain @ innovation

    # now use the Joseph form for numerically robust covariance updates
    identity = np.eye(len(state))
    correction_matrix = identity - kalman_gain @ H

    updated_covariance = (
        correction_matrix @ covariance @ correction_matrix.T
        + kalman_gain @ measurement_noise @ kalman_gain.T
    )

    return updated_state, updated_covariance
