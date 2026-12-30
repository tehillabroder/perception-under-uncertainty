import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception_under_uncertainty.navigation.quaternions import (
    axis_angle_to_quaternion,
    quaternion_multiply,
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


def test_quaternion_coefficients():
    q = axis_angle_to_quaternion([0, 0, 1], np.pi / 2)

    np.testing.assert_allclose(q, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


def test_composition_order():
    qx = axis_angle_to_quaternion([1, 0, 0], np.pi / 2)
    qy = axis_angle_to_quaternion([0, 1, 0], np.pi / 2)
    v = [0, 0, 1]

    # Reversing the rotation order should produce different results.
    np.testing.assert_allclose(
        rotate_vector(v, quaternion_multiply(qy, qx)),
        [0, -1, 0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        rotate_vector(v, quaternion_multiply(qx, qy)),
        [1, 0, 0],
        atol=1e-10,
    )


# If two of our functions contain complementary mistakes,
# a round-trip test might still pass. An independent reference gives us stronger evidence.
def test_against_scipy():
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    angle = 0.7
    v = np.array([2.0, -1.0, 3.0])

    q = axis_angle_to_quaternion(axis, angle)

    # I want an independent reference, not just internal consistency.
    expected = Rotation.from_rotvec(axis * angle).apply(v)

    np.testing.assert_allclose(rotate_vector(v, q), expected)


@pytest.mark.parametrize("axis", [[1, 2], [1, 2, 3, 4], [np.nan, 0, 1]])
def test_invalid_axis(axis):
    with pytest.raises(ValueError):
        axis_angle_to_quaternion(axis, 1.0)


def test_non_unit_quaternion():
    with pytest.raises(ValueError):
        rotate_vector([1, 0, 0], [2, 0, 0, 0])
