import random
import math
# from turtle import left, right
from expert import expert_model


def generate_dataset(n_samples):
    xs = []
    xy = []
    for _ in range(n_samples):
        distance = random.uniform(0,5) #distance to object from 0 to 5 metres
        heading_error = random.uniform(-math.pi,math.pi)    #radius
        left,right = expert_model(distance,heading_error)
        xs.append([distance,heading_error])
        xy.append([left,right])
    return xs,xy

def normalize_dataset(xs):
    normalized_xs = []
    for d,h_err in xs:
        d_norm = d/5
        omega_norm = h_err/math.pi
        normalized_xs.append([d_norm,omega_norm])
    return normalized_xs

