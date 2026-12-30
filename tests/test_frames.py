import numpy as np

from perception_under_uncertainty.navigation.frames import (
    enu_to_ned,
    express_in_rotated_frame,
    ned_to_enu,
)
from perception_under_uncertainty.navigation.quaternions import (
    axis_angle_to_quaternion,
    rotate_vector,
)


def test_active_vs_passive_rotation():
    v = np.array([1.0, 0.0, 0.0])
    q = axis_angle_to_quaternion([0, 0, 1], np.pi / 2)

    # Rotating the vector and rotating the frame
    # should produce opposite rotations.
    np.testing.assert_allclose(
        rotate_vector(v, q),
        [0, 1, 0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        express_in_rotated_frame(v, q),
        [0, -1, 0],
        atol=1e-10,
    )


def test_rotation_preserves_specific_force_magnitude():
    q = axis_angle_to_quaternion([0, 1, 0], np.pi / 6)

    level = np.array([0.0, 0.0, -9.81])
    tilted = express_in_rotated_frame(level, q)

    # Tilting a stationary sensor changes its readings,
    # but not the ideal magnitude of the specific force.
    np.testing.assert_allclose(
        tilted,
        [4.905, 0, -9.81 * np.cos(np.pi / 6)],
        atol=1e-10,
    )

    np.testing.assert_allclose(np.linalg.norm(tilted), 9.81)


def test_frame_round_trip():
    v = np.array([1.0, 2.0, 3.0])
    q = axis_angle_to_quaternion([1, 1, 0], 0.7)

    transformed = express_in_rotated_frame(v, q)
    recovered = rotate_vector(transformed, q)

    # Changing perspective and changing back
    # should recover the original coordinates.
    np.testing.assert_allclose(recovered, v)


def test_ned_to_enu():
    np.testing.assert_allclose(
        ned_to_enu([10, 5, -2]),
        [5, 10, 2],
    )


def test_enu_to_ned():
    np.testing.assert_allclose(
        enu_to_ned([5, 10, 2]),
        [10, 5, -2],
    )


def test_ned_enu_round_trip():
    v = np.array([1.0, 2.0, 3.0])

    # Changing conventions shouldn't lose information.
    np.testing.assert_allclose(
        enu_to_ned(ned_to_enu(v)),
        v,
    )


def test_conversion_preserves_length():
    v = np.array([1.0, 2.0, 3.0])

    np.testing.assert_allclose(
        np.linalg.norm(ned_to_enu(v)),
        np.linalg.norm(v),
    )
