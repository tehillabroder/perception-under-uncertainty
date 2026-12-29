from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from pyulog import ULog

LOG_PATH = Path("data/raw/navigation/sample.ulg")

ulog = ULog(str(LOG_PATH))
imu = ulog.get_dataset("sensor_combined").data

# Convert microseconds into seconds relative to the first measurement.
t = (imu["timestamp"] - imu["timestamp"][0]) / 1e6

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

for i, axis in enumerate(("X", "Y", "Z")):
    axes[0].plot(t, imu[f"accelerometer_m_s2[{i}]"], label=axis)
    axes[1].plot(t, imu[f"gyro_rad[{i}]"], label=axis)

axes[0].set_title("Accelerometer")
axes[0].set_ylabel("Specific force (m/s²)")

axes[1].set_title("Gyroscope")
axes[1].set_ylabel("Angular velocity (rad/s)")
axes[1].set_xlabel("Time (s)")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)

# first five seconds because they --appear to be a stationary period
stationary = t < 5

for sensor in ("accelerometer_m_s2", "gyro_rad"):
    print(f"\n{sensor}")

    for i, axis in enumerate(("X", "Y", "Z")):
        # for each sensor and each axis, extract the measurements within that period
        values = imu[f"{sensor}[{i}]"][stationary]

        print(
            f"{axis}: "
            f"mean={np.mean(values):.6f}, "
            f"std={np.std(values):.6f}"
        )

plt.tight_layout()
plt.savefig("inspect_imu_results.png", dpi=300)
plt.close()