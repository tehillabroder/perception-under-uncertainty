# State Estimation Under Uncertainty: EKF vs UKF

## Objective

My plan for this experiment is to assess how different Kalman filtering algorithms estimate physical states from noisy sensor measurements, and whether their estimated uncertainty reflects their actual estimation error.

This is particularly relevant to robotics and UAS, where systems rely on imperfect sensor measurements to understand their physical state.

## Implementation

I started by implementing a linear Kalman filter from scratch in Python, including prediction, measurement correction and covariance propagation.

I then built a simplified rotational simulation representing a fixed-axis laboratory test rig, with known angular position and angular velocity. To represent imperfect physical sensors, I simulated noisy measurements from a gyroscope and an optical displacement sensor.

Since both the physical dynamics and optical measurement model are nonlinear, I implemented two additional filters from scratch using NumPy:

- Extended Kalman Filter (EKF)
- Unscented Kalman Filter (UKF)

## How do they differ?

The EKF handles nonlinear functions by creating a local linear approximation using Jacobian matrices. This approximation is recalculated as the state estimate changes.

The UKF instead generates representative states, called sigma points, passes them through the nonlinear functions and reconstructs the estimated mean and covariance.

In theory, the UKF can better capture certain nonlinear relationships, but does that justify the additional computational cost?

## Initial results

I evaluated both filters using identical sensor measurements, initial conditions and noise assumptions.

| Metric | EKF | UKF |
|---|---:|---:|
| Angle RMSE | 0.787° | 0.787° |
| Angular velocity RMSE | 1.888°/s | 1.897°/s |
| 95% uncertainty coverage | 91.82% | 91.62% |

Interestingly, both filters closely followed the ground truth, with almost identical estimation accuracy.

Both also showed signs of overconfidence. Despite producing accurate estimates, the true angle fell within their predicted 95% uncertainty intervals only around 92% of the time.

## Repeated evaluation

To see whether these observations held beyond a single run, I evaluated both filters across 30 trials with different random sensor noise.

Alongside accuracy, coverage and execution time, I introduced two statistical consistency metrics:

- NIS: whether incoming sensor measurements agree with the filter's expectations.
- NEES: whether actual estimation errors agree with the filter's estimated uncertainty.

Both have a theoretical expected mean of 2 under ideal statistical assumptions in this experiment.

| Metric | EKF | UKF |
|---|---:|---:|
| Angle RMSE (°) | 0.824 ± 0.093 | 0.821 ± 0.087 |
| Angular velocity RMSE (°/s) | 1.891 ± 0.147 | 1.897 ± 0.147 |
| Uncertainty coverage (%) | 89.361 ± 4.417 | 89.395 ± 4.429 |
| Mean NIS | 2.042 ± 0.073 | 2.041 ± 0.073 |
| Mean NEES | 2.652 ± 0.441 | 2.656 ± 0.441 |
| Filtering runtime (ms) | 36.120 ± 4.292 | 107.541 ± 38.304 |

Values are reported as mean ± standard deviation across trials.

## What I found interesting

The UKF took approximately three times longer to execute in my implementation, without providing a meaningful improvement in accuracy or uncertainty calibration.

Perhaps more interestingly, both filters produced accurate estimates while underestimating their uncertainty. Their incoming sensor measurements appeared broadly consistent with expectations, yet their actual state estimation errors were larger than their covariance estimates suggested.

Greater mathematical complexity did not solve this problem.

Of course, these findings are limited to a simplified physical system with synthetic sensor noise. They do not establish that the EKF is generally superior to the UKF.

## What's next?

Now that I've implemented and evaluated these algorithms myself, we are goin to explore how they fit into the wider navigation system.

I plan to incorporate real inertial sensor recordings, coordinate frames, orientation representation and flight-controller architecture, starting with offline analysis of PX4 flight logs.

Rather than continuing to evaluate Kalman filters in isolation, I will demonstrate how the different components of a navigation system work together and what they can reliably infer from their sensors.