import numpy as np


# this is what we expect the sensors to measure
# given a particular physical state - before adding noise
def measurement_model(state):
    angle, angular_velocity = state

    # Normalised horizontal displacement
    optical_measurement = np.sin(angle)
    # Angular velocity measured by the gyroscope
    gyroscope_measurement = angular_velocity

    return np.array([optical_measurement, gyroscope_measurement])


# Using seed so we can reproduce this experiment
def simulate_measurements(
    true_states,
    optical_noise_std=0.035,
    gyroscope_noise_std=0.09,
    seed=42,
):
    rng = np.random.default_rng(seed)

    ideal_measurements = np.array([measurement_model(state) for state in true_states])

    noise_std = np.array(
        [
            optical_noise_std,
            gyroscope_noise_std,
        ]
    )

    sensor_noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=ideal_measurements.shape,
    )

    noisy_measurements = ideal_measurements + sensor_noise

    return noisy_measurements


# Off-diagonal entries are zero because we are assuming independent sensor noise
# Real sensors do not necessarily satisfy this assumption
def measurement_covariance(
    optical_noise_std=0.035,
    gyroscope_noise_std=0.09,
):
    return np.diag(
        [
            optical_noise_std**2,
            gyroscope_noise_std**2,
        ]
    )
