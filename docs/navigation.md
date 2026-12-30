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

## Stage 2: Coordinate frames and orientation

### The Plan

Show how rotations and coordinate transformations work, and why the frame in which a sensor reports its measurements matters.

### Implementation

I implemented and tested:

- Axis-angle representation of rotations.
- Quaternion construction, multiplication and conjugation.
- Vector rotation using unit quaternions.
- Coordinate transformations using inverse rotations.

### What I have covered

I started with simple 2D rotations before moving into three dimensions, where the order of rotations matters. Then I looked into quaternions as an alternative to Euler angles and tested some fundamental properties of rotations, including preservation of vector magnitude.

Very interesting distinction to note between rotating a vector and changing the coordinate frame in which that vector is described. The physical quantity itself doesn't necessarily change, but its numerical representation does.

### Connection to the previous experiment

Going back to the IMU measurements, this helps explain why accelerometer readings can change when the sensor changes orientation, even without translational acceleration.

For now, I've explored these concepts using controlled mathematical examples with known expected results, rather than applying them directly to the recorded flight data.

### Coordinate conventions

There is a difference between NED (North, East, Down) and ENU (East, North, Up), two coordinate conventions commonly used in robotics. The two systems describe the exact same physical quantity using different numerical values.

I implemented transformations between these conventions and wrote tests to check that changing coordinate frames preserves vector magnitude and that converting back recovers the original vector. This concludes my initial exploration of coordinate frames and orientation using controlled mathematical examples.

### Reproducing the experiment

Download the ULog recording linked above and save it as `data/raw/navigation/sample.ulg`. 

Recording SHA-256: 0954e2bce2f05d9fb30da4dc8dea651e78cc02e48b3b1497acabc115003d236b  data/raw/navigation/sample.ulg

From the repository root:

```bash
uv sync --locked
uv run python scripts/navigation/inspect_imu.py
uv run python scripts/navigation/inspect_timing.py
```

The IMU plot is saved to `docs/image.png`.

### Rotation conventions

My implementation uses Hamilton quaternions, scalar-first component ordering `[w, x, y, z]`, right-handed rotations and radians. Quaternion conjugation represents the inverse rotation for unit quaternions. FRD describes vehicle-fixed axes, whilst NED and ENU describe world-relative axes. They are not interchangeable. This experiement has independent verification against SciPy, explicit tests for rotation composition order and validation of quaternion inputs.