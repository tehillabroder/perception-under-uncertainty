import numpy as np

from perception_under_uncertainty.navigation.frames import (
    express_in_rotated_frame,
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


def test_frame_round_trip():
    v = np.array([1.0, 2.0, 3.0])
    q = axis_angle_to_quaternion([1, 1, 0], 0.7)

    transformed = express_in_rotated_frame(v, q)
    recovered = rotate_vector(transformed, q)

    # Changing perspective and changing back
    # should recover the original coordinates.
    np.testing.assert_allclose(recovered, v)
