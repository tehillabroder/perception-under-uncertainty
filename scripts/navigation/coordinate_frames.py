import numpy as np

theta = np.deg2rad(90)

R = np.array(
    [
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ]
)

v = np.array([1.0, 0.0])

print("Original vector:", v)
print("Rotated vector:", R @ v)
