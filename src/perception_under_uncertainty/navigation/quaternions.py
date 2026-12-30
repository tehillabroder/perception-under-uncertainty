"""Hamilton quaternions in scalar-first [w, x, y, z] order.

Rotations are right-handed and angles are expressed in radians.
rotate_vector performs an active rotation.
The product q2 * q1 applies q1 first, then q2.
"""

import numpy as np


def axis_angle_to_quaternion(axis, angle):
    axis = np.asarray(axis, dtype=float)

    if axis.shape != (3,) or not np.all(np.isfinite(axis)):
        raise ValueError("Expected a finite three-component axis")

    if np.ndim(angle) != 0 or not np.isfinite(angle):
        raise ValueError("Expected a finite scalar angle")

    norm = np.linalg.norm(axis)

    if norm == 0:
        raise ValueError("Rotation axis cannot be zero")

    # I only need the direction of the axis, not its magnitude.
    axis = axis / norm
    half_angle = angle / 2

    return np.array(
        [
            np.cos(half_angle),
            *(axis * np.sin(half_angle)),
        ]
    )


def quaternion_conjugate(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def rotate_vector(v, q):
    v = np.asarray(v, dtype=float)
    q = np.asarray(q, dtype=float)

    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("Expected a finite three-component vector")

    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected a finite four-component quaternion")

    if not np.isclose(np.linalg.norm(q), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Expected a unit quaternion")

    # I allow small numerical rounding errors, not arbitrary invalid rotations.
    q = q / np.linalg.norm(q)

    # Represent the vector as a quaternion so I can apply qvq*.
    v_quat = np.array([0.0, *v])

    rotated = quaternion_multiply(
        quaternion_multiply(q, v_quat),
        quaternion_conjugate(q),
    )

    return rotated[1:]
