import numpy as np
from scipy.integrate import solve_ivp


# this function doesn't predict the next state directly,
# it describes how the current state is changing
def rotational_dynamics(
    time,
    state,
    gravity=9.81,
    length=1.0,
    damping=0.15,
):
    angle, angular_velocity = state

    # Gravity produces a restoring acceleration.
    angular_acceleration = -(gravity / length) * np.sin(angle) - damping * angular_velocity

    # Return the rate of change of each state variable.
    return np.array(
        [
            angular_velocity,
            angular_acceleration,
        ]
    )


# the ground truth
def simulate_ground_truth(
    duration=10.0,
    sample_interval=0.02,
    initial_angle=1.0,
    initial_angular_velocity=0.0,
):
    timestamps = np.linspace(
        0.0,
        duration,
        round(duration / sample_interval) + 1,
    )

    initial_state = np.array(
        [
            initial_angle,
            initial_angular_velocity,
        ]
    )

    # Numerically integrate the physical equations.
    solution = solve_ivp(
        rotational_dynamics,
        t_span=(0.0, duration),
        y0=initial_state,
        t_eval=timestamps,
        rtol=1e-10,
        atol=1e-12,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return timestamps, solution.y.T
