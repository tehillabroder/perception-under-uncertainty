import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from perception_under_uncertainty.state_estimation import ekf, ukf
from perception_under_uncertainty.state_estimation.metrics import (
    normalised_squared_error,
    root_mean_squared_error,
    uncertainty_coverage,
)
from perception_under_uncertainty.state_estimation.sensors import (
    measurement_covariance,
    measurement_model,
    simulate_measurements,
)
from perception_under_uncertainty.state_estimation.simulation import (
    simulate_ground_truth,
)

NUMBER_OF_TRIALS = 30
OUTPUT_DIR = Path("results/state_estimation")

# Calculate the predicted measurement uncertainty
# The EKF and UKF calculate this differently, so we need to account for that when computing NIS


def predicted_measurement_statistics(
    estimator,
    state,
    covariance,
    measurement_noise,
):
    if estimator is ekf:
        H = ekf.measurement_jacobian(state)

        predicted_measurement = measurement_model(state)

        innovation_covariance = H @ covariance @ H.T + measurement_noise

    else:
        points, mean_weights, covariance_weights = ukf.sigma_points(
            state,
            covariance,
        )

        measurement_points = np.array([measurement_model(point) for point in points])

        predicted_measurement, innovation_covariance = ukf.unscented_transform(
            measurement_points,
            mean_weights,
            covariance_weights,
        )

        innovation_covariance += measurement_noise

    return predicted_measurement, innovation_covariance


# Evaluate one filter over one simulation
def evaluate_estimator(
    estimator,
    timestamps,
    true_states,
    measurements,
):
    state = np.array([0.7, 0.0])

    covariance = np.diag([0.3**2, 0.3**2])
    process_noise = np.diag([1e-5, 1e-4])
    measurement_noise = measurement_covariance()

    estimated_states = []
    estimated_covariances = []

    nis_values = []
    nees_values = []

    filtering_time = 0.0

    for index, measurement in enumerate(measurements):
        # Prediction
        if index > 0:
            dt = timestamps[index] - timestamps[index - 1]

            start = perf_counter()

            state, covariance = estimator.predict(
                state,
                covariance,
                process_noise,
                dt,
            )

            filtering_time += perf_counter() - start

        # NIS measures consistency before the correction.
        predicted_measurement, innovation_covariance = predicted_measurement_statistics(
            estimator,
            state,
            covariance,
            measurement_noise,
        )

        innovation = measurement - predicted_measurement

        nis_values.append(
            normalised_squared_error(
                innovation,
                innovation_covariance,
            )
        )

        # Correction
        start = perf_counter()

        state, covariance = estimator.update(
            state,
            covariance,
            measurement,
            measurement_noise,
        )

        filtering_time += perf_counter() - start

        # NEES measures state estimation consistency
        # after incorporating the measurement.
        state_error = state - true_states[index]

        nees_values.append(
            normalised_squared_error(
                state_error,
                covariance,
            )
        )

        estimated_states.append(state.copy())
        estimated_covariances.append(covariance.copy())

    estimated_states = np.array(estimated_states)
    estimated_covariances = np.array(estimated_covariances)

    rmse = root_mean_squared_error(
        estimated_states,
        true_states,
    )

    coverage = uncertainty_coverage(
        estimated_states[:, 0],
        true_states[:, 0],
        estimated_covariances[:, 0, 0],
    )
    # only timing the prediction and correction operations
    # (excluding simulation, metric calculations and file generation from the benchmark)
    return {
        "angle_rmse_deg": float(np.rad2deg(rmse[0])),
        "angular_velocity_rmse_deg_s": float(np.rad2deg(rmse[1])),
        "coverage_percent": coverage * 100,
        "mean_nis": float(np.mean(nis_values)),
        "mean_nees": float(np.mean(nees_values)),
        "runtime_ms": filtering_time * 1000,
    }


# Running the 30 controlled trials
def main():
    timestamps, true_states = simulate_ground_truth()

    results = []

    estimators = {
        "EKF": ekf,
        "UKF": ukf,
    }

    for seed in range(NUMBER_OF_TRIALS):
        # Both filters receive identical measurements in each trial.
        measurements = simulate_measurements(
            true_states,
            seed=seed,
        )

        for name, estimator in estimators.items():
            metrics = evaluate_estimator(
                estimator,
                timestamps,
                true_states,
                measurements,
            )

            results.append(
                {
                    "seed": seed,
                    "filter": name,
                    **metrics,
                }
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "comparison.csv"

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0]),
        )

        writer.writeheader()
        writer.writerows(results)

    # Summarise performance across all random seeds.
    for name in estimators:
        filter_results = [row for row in results if row["filter"] == name]

        print(f"\n{name} results:")

        for metric in filter_results[0]:
            if metric in ("seed", "filter"):
                continue

            values = [row[metric] for row in filter_results]

            print(f"{metric}: {np.mean(values):.3f} +/- {np.std(values, ddof=1):.3f}")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
