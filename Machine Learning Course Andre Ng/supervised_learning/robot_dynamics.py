import math
import numpy as np

# Translational dynamics

def net_force(motor_force, friction_force):
    return motor_force - friction_force


def linear_acceleration(force, mass):
    return force / mass


def linear_velocity(v0, a, t):
    return v0 + a*t


def linear_position(x0, v0, a, t):
    return x0 + v0*t + 0.5*a*t**2


# Torque and inertia

def torque(r, force, angle):
    return r * force * math.sin(math.radians(angle))


def moment_of_inertia(mass, r):
    return mass * r**2


def total_inertia(masses, distances):
    total = 0
    for mass, r in zip(masses, distances):
        total += moment_of_inertia(mass, r)
    return total


def gravity_torque(mass, r, g=9.81):
    F = mass * g
    return F * r


# Rotational dynamics

def net_torque(motor, gravity, friction):
    return motor - gravity - friction


def angular_acceleration(torque, inertia):
    return torque / inertia


def angular_velocity(w0, alpha, t):
    return w0 + alpha*t


def angular_position(theta0, w0, alpha, t):
    return theta0 + w0*t + 0.5*alpha*t**2

import numpy as np

M = np.array([
    [4, 1],
    [1, 2]
])

gravity = np.array([3, 2])

coriolis = np.array([1, 1])

q_acc = np.array([2, 3])



def inverse_dynamics(M, q_acc, gravity, coriolis):
    return (M @ q_acc) + coriolis + gravity


def forward_dynamics(M, tau, gravity, coriolis):
    return np.linalg.solve(M, tau - gravity - coriolis)

def validate_dynamics(M, q_acc, gravity, coriolis):
    tau = inverse_dynamics(M,q_acc,gravity,coriolis)
    recovered = forward_dynamics(M,tau,gravity,coriolis)
    return np.allclose(q_acc,tau)

