import numpy as np
import matplotlib.pyplot as plt
from integration import EulerIntegration

G = 4 * np.pi ** 2  # Gravitational constant in AU^3 / (yr^2 * solar mass)
M = 1.0 # Mass of the central body (e.g., Sun) in solar masses
GM = G * M  # Gravitational parameter

# Takes the current state and returns the derivative of the state vector
def gravity_derivative(t, state, GM=GM):
    x, y, vx, vy = state
    r = np.sqrt(x**2 + y**2)
    ax = -GM * x / r**3
    ay = -GM * y / r**3
    return np.array([vx, vy, ax, ay])

# Computes the initial state vector for a given semi-major axis and eccentricity
def initial_state(a, e, GM=GM):
    r_peri = a * (1 - e)  # Periapsis distance
    v_peri = np.sqrt(GM * (2 / r_peri - 1 / a))  # Vis-viva equation
    return np.array([r_peri, 0.0, 0.0, v_peri])  # [x, y, vx, vy]

t_values, states = EulerIntegration(0.0, initial_state(1.0, 0.0167), gravity_derivative, 0.01, 10000)

x_values = [state[0] for state in states]
y_values = [state[1] for state in states]

plt.plot(x_values, y_values)
plt.xlabel('x (AU)')
plt.ylabel('y (AU)')
plt.title('Orbit Trajectory')
plt.grid(True)
plt.axis('equal')
plt.show()

