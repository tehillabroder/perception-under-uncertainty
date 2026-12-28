# State Estimation Under Uncertainty: EKF vs UKF

## Objective

My plan for this experiment is to assess how different Kalman filtering algorithms estimate physical states from noisy sensor measurements, and whether their estimated uncertainty reflects their actual estimation error.

This is particularly relevant to robotics and UAS, where systems rely on imperfect sensor measurements to estimate their physical state.

## Implementation

I started by implementing a linear Kalman filter from scratch in Python, including its prediction, measurement update and covariance propagation.

I then built a simplified rotational simulation representing a fixed-axis laboratory test rig. The simulation produces ground truth for angular position and angular velocity.

To represent imperfect physical sensors, I simulated noisy measurements from a gyroscope and an optical displacement sensor.

Since both the physical dynamics and optical measurement model are nonlinear, I implemented two additional filters from scratch using NumPy:

- Extended Kalman Filter (EKF)
- Unscented Kalman Filter (UKF)

Both filters were evaluated using identical sensor measurements, initial conditions and noise assumptions.

## The difference between the EKF and UKF

The EKF handles nonlinear functions by creating a local linear approximation using Jacobian matrices. This approximation is recalculated as the state estimate changes.

The UKF instead generates a small number of representative states, called sigma points, and passes them through the nonlinear functions. It then reconstructs the estimated mean and covariance from the transformed points.

The UKF can capture certain nonlinear relationships better without requiring Jacobians, although this usually can come at an additional computational cost.

## Initial results

| Metric | EKF | UKF |
|---|---:|---:|
| Angle RMSE | 0.787° | 0.787° |
| Angular velocity RMSE | 1.888°/s | 1.897°/s |
| 95% uncertainty interval coverage | 91.82% | 91.62% |

Both filters closely follow the ground truth and quickly correct their initial estimation error.

It was interesting to find that the UKF did not provide a noticeable improvement over the EKF under the current experimental conditions. The additional mathematical complexity has not translated into better estimation accuracy in this particular run.

Both filters also show signs of slight overconfidence. Although the estimated angle is accurate, the ground truth falls within the predicted 95% uncertainty interval only around 92% of the time.

This highlights an important distinction between estimation accuracy and uncertainty calibration. A filter can produce accurate estimates while still underestimating its uncertainty.

## Limitations and next steps

These results are based on a single synthetic experiment with simplified physics and independent Gaussian sensor noise. They are not sufficient to establish which filter performs better in general or how either would perform on real uas-type hardware.

The next stage will investigate:

- Performance across multiple random seeds.
- Sensitivity to nonlinear dynamics and sensor noise.
- Statistical consistency using NIS and NEES.
- Computational cost.
- Analysis of real sensor recordings.

I'd like to address not just how accurately a system estimates its physical state, but how reliably it represents its own uncertainty.