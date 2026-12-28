"""
Metric      What it tells us
RMSE        How wrong is my estimate?
Coverage	How often is the truth inside my uncertainty interval?
NIS	        Are my measurement errors consistent with my expected measurement uncertainty?
NEES	    Are my state estimation errors consistent with my estimated state uncertainty?
"""

import numpy as np


def root_mean_squared_error(estimated_states, true_states):
    errors = estimated_states - true_states

    return np.sqrt(np.mean(errors**2, axis=0))


def uncertainty_coverage(estimated_values, true_values, variances):
    standard_deviations = np.sqrt(variances)

    lower_bound = estimated_values - 1.96 * standard_deviations
    upper_bound = estimated_values + 1.96 * standard_deviations

    inside_interval = (true_values >= lower_bound) & (true_values <= upper_bound)

    return float(np.mean(inside_interval))


def normalised_squared_error(error, covariance):
    # Used by both NIS and NEES.
    # Solve the linear system instead of explicitly inverting covariance.
    return float(error.T @ np.linalg.solve(covariance, error))
