import numpy as np
import matplotlib.pyplot as plt

# Implementation for first order Euler integration
#
# t0: initial time
# y0: initial value
# f: function representing the derivative dy/dt = f(t, y)
# dt: time step size
# numSteps: number of integration steps
def EulerIntegration (t0, y0, f, dt, numSteps):
    y = [y0]
    t = [t0]

    for i in range(numSteps):
        t.append(t[-1] + dt)
        y.append(y[-1] + dt * f(t[-1], y[-1]))
    return t, y

# Implementation for fourth order Runge-Kutta integration
#
# t0: initial time
# y0: initial value
# f: function representing the derivative dy/dt = f(t, y)
# dt: time step size
# numSteps: number of integration steps
def RungeKutta (t0, y0, f, dt, numSteps):
    y = [y0]
    t = [t0]

    for i in range(numSteps):
        k1 = dt * f(t[-1], y[-1])
        k2 = dt * f(t[-1] + dt / 2, y[-1] + k1 / 2)
        k3 = dt * f(t[-1] + dt / 2, y[-1] + k2 / 2)
        k4 = dt * f(t[-1] + dt, y[-1] + k3)

        y.append(y[-1] + (k1 + 2 * k2 + 2 * k3 + k4) / 6)
        t.append(t[-1] + dt)
    return t, y

# Plots the results of Euler integration and optionally the true solution
def PlotEulerIntegration(t0, y0, f, dt, numSteps, true_solution=None):
    t_values, y_values = EulerIntegration(t0, y0, f, dt, numSteps)

    plt.plot(t_values, y_values, marker='o')
    if (true_solution is not None):
        plt.plot(t_values, [true_solution(t) for t in t_values], linestyle='--', color='red', label='True Solution' if true_solution else 'Euler Approximation')
    plt.xlabel('Time (t)')
    plt.ylabel('Value (y)')
    plt.title('Euler Integration')
    plt.grid(True)
    plt.show()

# Plots the results of Runge-Kutta integration and optionally the true solution
def PlotRungeKuttaIntegration(t0, y0, f, dt, numSteps, true_solution=None):
    t_values, y_values = RungeKutta(t0, y0, f, dt, numSteps)

    plt.plot(t_values, y_values, marker='o')
    if (true_solution is not None):
        plt.plot(t_values, [true_solution(t) for t in t_values], linestyle='--', color='red', label='True Solution' if true_solution else 'Runge-Kutta Approximation')
    plt.xlabel('Time (t)')
    plt.ylabel('Value (y)')
    plt.title('Runge-Kutta Integration')
    plt.grid(True)
    plt.show()


