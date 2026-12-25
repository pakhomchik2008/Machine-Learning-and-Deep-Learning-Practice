import numpy as np



def expert_model(distamce,heading_eroor,Kv = 0.5,Kw=1):
    vel = Kv * distamce
    omega = Kw * heading_eroor
    left = np.clip(vel - omega,-1,1)
    right = np.clip(vel + omega,-1,1)
    return left, right

print(expert_model(1.5, 0.3, 0.5,1.0))
# Expected: (0.45, 1.0)

print(expert_model(1.0, -0.3, 0.5,1.0))
# Expected: (0.8, 0.2)

print(expert_model(0.0, 0.0, 0.5,1.0))
# Expected: (0.0, 0.0)
