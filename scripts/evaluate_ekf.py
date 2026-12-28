import matplotlib.pyplot as plt
import numpy as np

from perception_under_uncertainty.state_estimation.ekf import (
    predict,
    update,
)
from perception_under_uncertainty.state_estimation.sensors import (
    measurement_covariance,
    simulate_measurements,
)
from perception_under_uncertainty.state_estimation.simulation import (
    simulate_ground_truth,
)

timestamps, true_states = simulate_ground_truth()
measurements = simulate_measurements(true_states)

# initialising the estimated angle to 0.7 radians,
# even though our true initial angle is 1.0.
estimated_state = np.array([0.7, 0.0])

# Initial uncertainty about each state variable.
covariance = np.diag([0.3**2, 0.3**2])

# Uncertainty introduced by imperfect physical predictions.
process_noise = np.diag([1e-5, 1e-4])

# Uncertainty associated with sensor measurements.
measurement_noise = measurement_covariance()

estimated_states = []
estimated_covariances = []

# At every time step, the estimator predicts what the physical system is doing,
# receives new sensor evidence and corrects its estimate.
for index, measurement in enumerate(measurements):
    # Predict how the physical state has changed since
    # the previous measurement.
    if index > 0:
        dt = timestamps[index] - timestamps[index - 1]

        estimated_state, covariance = predict(
            estimated_state,
            covariance,
            process_noise,
            dt,
        )

    # Correct the prediction using the sensor measurements.
    estimated_state, covariance = update(
        estimated_state,
        covariance,
        measurement,
        measurement_noise,
    )

    # Store the results for subsequent evaluation.
    estimated_states.append(estimated_state.copy())
    estimated_covariances.append(covariance.copy())


estimated_states = np.array(estimated_states)
estimated_covariances = np.array(estimated_covariances)

# calculate estimation error
estimation_errors = estimated_states - true_states

rmse = np.sqrt(np.mean(estimation_errors**2, axis=0))

angle_rmse, angular_velocity_rmse = rmse

# how accurate our estimated physical state actually is
# (note that accuracy alone doesn't tell us whether the filter's uncertainty is trustworthy)
print(f"Angle RMSE: {np.rad2deg(angle_rmse):.3f} degrees")
print(f"Angular velocity RMSE: {np.rad2deg(angular_velocity_rmse):.3f} deg/s")

# The diagonal elements of our covariance matrix contain the estimated variances.
# Taking their square roots gives us standard deviations.
# visualise the estimated uncertainty
estimated_angles = estimated_states[:, 0]
true_angles = true_states[:, 0]

angle_std = np.sqrt(estimated_covariances[:, 0, 0])

# approximate 95% marginal uncertainty interval
lower_bound = estimated_angles - 1.96 * angle_std
upper_bound = estimated_angles + 1.96 * angle_std

# check how often the true angle falls within
# the estimated 95% uncertainty interval
inside_interval = (true_angles >= lower_bound) & (true_angles <= upper_bound)

coverage = np.mean(inside_interval)

print(f"95% uncertainty interval coverage: {coverage:.2%}")

plt.figure(figsize=(10, 5))

plt.plot(
    timestamps,
    np.rad2deg(true_angles),
    label="Ground truth",
)

plt.plot(
    timestamps,
    np.rad2deg(estimated_angles),
    linestyle="--",
    label="EKF estimate",
)

plt.fill_between(
    timestamps,
    np.rad2deg(lower_bound),
    np.rad2deg(upper_bound),
    alpha=0.2,
    label="95% uncertainty interval",
)

plt.xlabel("Time (s)")
plt.ylabel("Angle (degrees)")
plt.title("Extended Kalman Filter: Rotational State Estimation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("ekf_results.png", dpi=150)
plt.close()
