import numpy as np

from perception_under_uncertainty.navigation.quaternions import (
    quaternion_conjugate,
    rotate_vector,
)


def express_in_rotated_frame(v, q):
    """Express a fixed vector in a frame rotated by q."""

    # The vector hasn't moved. I'm changing the perspective
    # from which I describe it, so I need the inverse rotation.
    return rotate_vector(v, quaternion_conjugate(q))


def ned_to_enu(v):
    north, east, down = v

    # Same physical vector, different axis convention.
    return np.array([east, north, -down])


def enu_to_ned(v):
    east, north, up = v

    return np.array([north, east, -up])
