import matplotlib.pyplot as plt
import numpy as np

from perception_under_uncertainty.state_estimation.sensors import (
    simulate_measurements,
)
from perception_under_uncertainty.state_estimation.simulation import (
    simulate_ground_truth,
)

timestamps, true_states = simulate_ground_truth()

measurements = simulate_measurements(true_states)

true_displacement = np.sin(true_states[:, 0])
true_angular_velocity = true_states[:, 1]

fig, axes = plt.subplots(2, 1, sharex=True)

axes[0].plot(
    timestamps,
    true_displacement,
    label="Ground truth",
)

axes[0].scatter(
    timestamps,
    measurements[:, 0],
    s=5,
    alpha=0.5,
    label="Optical measurements",
)

axes[0].set_ylabel("Normalised displacement")

axes[1].plot(
    timestamps,
    true_angular_velocity,
    label="Ground truth",
)

axes[1].scatter(
    timestamps,
    measurements[:, 1],
    s=5,
    alpha=0.5,
    label="Gyroscope measurements",
)

axes[1].set_ylabel("Angular velocity (rad/s)")
axes[1].set_xlabel("Time (s)")

for axis in axes:
    axis.legend()
    axis.grid(True)

plt.tight_layout()
plt.show()
