# Navigation under GNSS unavailability

## Stage 1: IMU measurement analysis

### The Plan

Understand the physical measurements used by navigation systems and quantify their uncertainty using real sensor recordings.

### Data

- Platform: Holybro X500 V2
- Firmware: PX4 v1.18.0
- Recording duration: 88 seconds
- IMU samples: 17,808
- Source: [PX4 public flight log](https://logs.px4.io/plot_app?log=75f13f4a-9059-4650-b53d-64b0b3b46137)

### Observations

![Accelerometer and Gyroscope Plot](image.png)

Visual inspection showed quite big differences in sensor variability between apparently stationary periods and periods of vehicle activity. This encouraged an investigation into the first five seconds of the recording, checking the mean and standard deviation of each inertial measurement channel.

| Sensor | Axis | Mean | Standard deviation |
|---|---|---:|---:|
| Accelerometer | X | 0.051531 | 0.019043 |
| Accelerometer | Y | −0.003759 | 0.019903 |
| Accelerometer | Z | −9.772431 | 0.021447 |
| Gyroscope | X | −0.001624 | 0.002565 |
| Gyroscope | Y | 0.002069 | 0.002618 |
| Gyroscope | Z | −0.001087 | 0.002578 |

Accelerometer measurements are in m/s² and gyroscope measurements are in rad/s.

### What this indicates

Even during a seemingly stationary period, sensor measurements have variability and systematic deviations from ideal stationary, level measurements.

Accelerometer offsets may result from sensor bias or orientation relative to gravity. Persistent gyroscope offsets could introduce accumulated orientation errors.

The stationary interval was selected through visual inspection and has not been independently verified. These statistics therefore represent preliminary estimates of measurement variability, rather than a validated sensor noise model.

### Connection to state estimation

Why did we do this experiment at all?

In the Kalman filter implementation, I manually assigned values to represent uncertainty.

Here, I've taken real physical sensor measurements and started quantifying their imperfections. Rather than randomly assuming that a sensor is noisy, I can see empirical evidence of its variability.

Also, it is clear that a non-zero accelerometer reading does not necessarily mean that the vehicle is accelerating. It could be orientation, bias or real acceleration. This ambiguity is why my next step is exploring coordinate frames.

The theme of this experiment is to distinguish what a sensor measures from what we can reliably infer from it.