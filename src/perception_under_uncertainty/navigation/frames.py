from perception_under_uncertainty.navigation.quaternions import (
    quaternion_conjugate,
    rotate_vector,
)


def express_in_rotated_frame(v, q):
    """Express a fixed vector in a frame rotated by q."""

    # The vector hasn't moved. I'm changing the perspective
    # from which I describe it, so I need the inverse rotation.
    return rotate_vector(v, quaternion_conjugate(q))
