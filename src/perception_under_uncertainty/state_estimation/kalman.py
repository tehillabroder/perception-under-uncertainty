import numpy as np


def predict(x, P, F, Q):
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q

    return x_pred, P_pred


def update(x, P, z, H, R):
    # Innovation is difference between actual and predicted measurements.
    innovation = z - H @ x

    # Innovation covariance i.e. expected uncertainty in that difference
    S = H @ P @ H.T + R

    # Kalman gain -how much weight to give the new measurement.
    K = np.linalg.solve(S, H @ P).T

    # Correct the predicted state using that measurement
    x_updated = x + K @ innovation

    # Update the state covariance using the Joseph
    # form for better numeric stability
    eye = np.eye(len(x))
    I_KH = eye - K @ H

    P_updated = I_KH @ P @ I_KH.T + K @ R @ K.T

    return x_updated, P_updated
