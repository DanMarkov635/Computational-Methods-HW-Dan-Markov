
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import jax.numpy as jnp
from jax import jit
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("radius", type=float)
args = parser.parse_args()


@jit
def free_path_calc(mfp, u):
    return -mfp * jnp.log(u)


@jit
def density_calc(r, R_sun):
    return 2.5 * 10**26 * jnp.exp(-jnp.abs(r)/(0.096 * R_sun))


run = np.zeros(1000)

for j in range(1000):

    mfp = 1
    x = 0.0
    time = 0.0
    c = 3.0 * 10**8
    x_vals = np.array(x)
    t_vals = np.array(time)
    distance = 10 * mfp

    rng = np.random.default_rng()

    free_path = float(free_path_calc(mfp, rng.random()))

    x += free_path
    time += free_path / c

    x_vals = np.append(x_vals, x)
    t_vals = np.append(t_vals, time)

    while (x < distance) and (x >= -distance):

        free_path = float(free_path_calc(mfp, rng.random()))

        cos_theta = rng.uniform(-1.0, 1.0)
        phi = rng.random() * 2 * np.pi

        x += free_path * cos_theta
        time += free_path / c

        x_vals = np.append(x_vals, x)
        t_vals = np.append(t_vals, time)

    if (x_vals[-1] > distance):
        extra_dist_x = x_vals[-1] - distance
        extra_t = (extra_dist_x / (x_vals[-1] - x_vals[-2])) * (t_vals[-1] - t_vals[-2])

        x_vals[-1] = x_vals[-1] - extra_dist_x
        t_vals[-1] = t_vals[-1] - extra_t

    elif (x_vals[-1] < -distance):
        extra_dist_x = -x_vals[-1] - distance
        extra_t = (extra_dist_x / (x_vals[-2] - x_vals[-1])) * (t_vals[-1] - t_vals[-2])

        x_vals[-1] = x_vals[-1] + extra_dist_x
        t_vals[-1] = t_vals[-1] - extra_t

    if abs(x_vals[-1] - 10.0) < 0.01:
        run[j] = t_vals[-1]
    elif abs(x_vals[-1] + 10.0) < 0.01:
        run[j] = -t_vals[-1]


r = args.radius * 696340 * 10**3
Dir = 1
cross_section = 6.652 * 10**(-25)
R_sun = 696340 * 10**3

while abs(r) < 0.9 * R_sun:

    density = float(density_calc(r, R_sun))
    random_number = rng.integers(0, 1000)
    mfp = (1 / (cross_section * density)) / 100
    jump = 10 * mfp

    if Dir > 0:
        if run[random_number] > 0:
            r = r + jump
        elif run[random_number] < 0:
            Dir = -1 * Dir
            r = r - jump

    elif Dir < 0:
        if run[random_number] > 0:
            r = r - jump
        elif run[random_number] < 0:
            r = r + jump
            Dir = -1 * Dir

    time = time + abs(run[random_number]) * mfp

print("Final radius:", r / R_sun)
print("Photon travel time:", time)
