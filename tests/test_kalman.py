import numpy as np

from perception_under_uncertainty.state_estimation.kalman import predict, update


# check whether the Kalman filter correctly predicts and updates a simple one dimensional state
def test_predict_and_update():
    # state initially believed to be 0, uncertainty (variance) of 1
    x = np.array([0.0])
    P = np.array([[1.0]])

    # F: state is expected to remain unchanged over time.
    # Q: prediction model is imperfect so introduce additional uncertainty of 1
    F = np.array([[1.0]])
    Q = np.array([[1.0]])

    # H: sensor measures state directly.
    # R: sensor measurement has noise variance of 2.
    H = np.array([[1.0]])
    R = np.array([[2.0]])

    # sensor reports a value of 4, although our current estimate is 0
    z = np.array([4.0])

    # test the prediction
    x, P = predict(x, P, F, Q)

    # the state hould remain at 0
    # but its uncertainty should increase from 1 to 2 because of the process noise.
    np.testing.assert_allclose(x, [0.0])
    np.testing.assert_allclose(P, [[2.0]])

    x, P = update(x, P, z, H, R)

    np.testing.assert_allclose(x, [2.0])
    np.testing.assert_allclose(P, [[1.0]])


def test_multidimensional_prediction():
    x = np.array([0.0, 2.0])
    P = np.eye(2)

    dt = 1.0

    F = np.array(
        [
            [1.0, dt],
            [0.0, 1.0],
        ]
    )

    Q = np.zeros((2, 2))

    x, P = predict(x, P, F, Q)

    np.testing.assert_allclose(x, [2.0, 2.0])

    np.testing.assert_allclose(
        P,
        [
            [2.0, 1.0],
            [1.0, 1.0],
        ],
    )
