import numpy as np
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--Duration", type=float, default=10.0)
parser.add_argument("--Time_step", type=float, default=0.01)
parser.add_argument("--x", type=float, default=1.0)
parser.add_argument("--y", type=float, default=0.0)
parser.add_argument("--v_x", type=float, default=0.0)
parser.add_argument("--v_y", type=float, default=1.0)
parser.add_argument("--M", type=float, default=10.0)
parser.add_argument("--L", type=float, default=2.0)
parser.add_argument("--m", type=float, default=1.0)
parser.add_argument("--G", type=float, default=1.0)

args = parser.parse_args()

t = 0.0
Duration = args.Duration
Time_step = args.Time_step

x = args.x
y = args.y

x_vals = np.array([])
y_vals = np.array([])

x_vals = np.append(x_vals, x)
y_vals = np.append(y_vals, y)

x_vals[0] = x
y_vals[0] = y

v_x = args.v_x
v_y = args.v_y

M = args.M
L = args.L
m = args.m
G = args.G

def accel_x(x,y):
  r = np.sqrt(x**2 + y**2)
  deriv_vx = -G * M * x / (r ** 2 * np.sqrt(r**2 + L ** 2 / 4))
  return deriv_vx

def accel_y(x,y):
  r = np.sqrt(x**2 + y**2)
  deriv_vy = -G * M * y / (r ** 2 * np.sqrt(r**2 + L ** 2 / 4))
  return deriv_vy

def rung_kutta(pos_a, pos_b, deriv_a, deriv_b, vel_a, vel_b, h):

    k1_a = h * vel_a
    k1_b = h * vel_b
    k1_va = h * deriv_a(pos_a, pos_b)
    k1_vb = h * deriv_b(pos_a, pos_b)

    k2_a = h * (vel_a + 0.5 * k1_va)
    k2_b = h * (vel_b + 0.5 * k1_vb)
    k2_va = h * deriv_a(pos_a + 0.5 * k1_a, pos_b + 0.5 * k1_b)
    k2_vb = h * deriv_b(pos_a + 0.5 * k1_a, pos_b + 0.5 * k1_b)

    k3_a = h * (vel_a + 0.5 * k2_va)
    k3_b = h * (vel_b + 0.5 * k2_vb)
    k3_va = h * deriv_a(pos_a + 0.5 * k2_a, pos_b + 0.5 * k2_b)
    k3_vb = h * deriv_b(pos_a + 0.5 * k2_a, pos_b + 0.5 * k2_b)

    k4_a = h * (vel_a + k3_va)
    k4_b = h * (vel_b + k3_vb)
    k4_va = h * deriv_a(pos_a + k3_a, pos_b + k3_b)
    k4_vb = h * deriv_b(pos_a + k3_a, pos_b + k3_b)


    a = pos_a + (k1_a + 2*k2_a + 2*k3_a + k4_a) / 6
    b = pos_b + (k1_b + 2*k2_b + 2*k3_b + k4_b) / 6
    v_a = vel_a + (k1_va + 2*k2_va + 2*k3_va + k4_va) / 6
    v_b = vel_b + (k1_vb + 2*k2_vb + 2*k3_vb + k4_vb) / 6

    return a, b, v_a, v_b

while t < Duration:
  t = t + Time_step
  x,y,v_x,v_y = rung_kutta(x, y, accel_x, accel_y, v_x,v_y, Time_step)
  x_vals = np.append(x_vals, x)
  y_vals = np.append(y_vals, y)


plt.plot(x_vals, y_vals, label = "Ball bearing")
plt.scatter(0, 0, color="red", label="Rod")
plt.xlabel("x")
plt.ylabel("y")
plt.axis("equal")
plt.legend()
plt.show()
