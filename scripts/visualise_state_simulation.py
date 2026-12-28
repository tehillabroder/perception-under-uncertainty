import matplotlib.pyplot as plt
import numpy as np

from perception_under_uncertainty.state_estimation.simulation import (
    simulate_ground_truth,
)

timestamps, true_states = simulate_ground_truth()

true_angles = true_states[:, 0]
true_angular_velocities = true_states[:, 1]

fig, axes = plt.subplots(2, 1, sharex=True)

axes[0].plot(timestamps, np.rad2deg(true_angles))
axes[0].set_ylabel("Angle (degrees)")
axes[0].set_title("Rotational state simulation")
axes[0].grid(True)

axes[1].plot(
    timestamps,
    np.rad2deg(true_angular_velocities),
)
axes[1].set_ylabel("Angular velocity (deg/s)")
axes[1].set_xlabel("Time (s)")
axes[1].grid(True)

plt.tight_layout()
plt.show()
