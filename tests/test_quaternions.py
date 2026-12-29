import numpy as np
import pytest

from perception_under_uncertainty.navigation.quaternions import (
    axis_angle_to_quaternion,
    rotate_vector,
)


def test_unit_quaternion():
    q = axis_angle_to_quaternion([0, 0, 1], np.pi / 2)

    np.testing.assert_allclose(np.linalg.norm(q), 1.0)


@pytest.mark.parametrize(
    "axis, expected",
    [
        ([1, 0, 0], [1, -0.5, 1]),
        ([0, 1, 0], [0.5, 1, -1]),
        ([0, 0, 1], [-1, 1, 0.5]),
    ],
)
def test_rotation(axis, expected):
    # I know the expected result of a 90-degree rotation.
    v = np.array([1.0, 1.0, 0.5])
    q = axis_angle_to_quaternion(axis, np.pi / 2)

    np.testing.assert_allclose(
        rotate_vector(v, q),
        expected,
        atol=1e-10,
    )


def test_rotation_preserves_length():
    v = np.array([1.0, 2.0, 3.0])
    q = axis_angle_to_quaternion([1, 1, 0], 0.7)

    # A rotation should change direction, not magnitude.
    np.testing.assert_allclose(
        np.linalg.norm(rotate_vector(v, q)),
        np.linalg.norm(v),
    )


def test_zero_axis():
    with pytest.raises(ValueError):
        axis_angle_to_quaternion([0, 0, 0], 1.0)
