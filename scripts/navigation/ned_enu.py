import numpy as np

from perception_under_uncertainty.navigation.frames import (
    enu_to_ned,
    ned_to_enu,
)

# 10 north, 5 east, and -2 down (which means 2 up)
v = np.array([10.0, 5.0, -2.0])

enu = ned_to_enu(v)
recovered = enu_to_ned(enu)

print("NED:", v)
print("ENU:", enu)
print("Recovered NED:", recovered)
