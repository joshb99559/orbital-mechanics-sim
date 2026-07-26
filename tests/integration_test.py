from src.integration import EulerIntegration

def test_EulerIntegration():
    y0 = 1.0
    t0 = 0.0
    dt = 0.1

    f = lambda t, y: y  # Example function: dy/dt = y

    numSteps = 10

    result = EulerIntegration(t0, y0, f, dt, numSteps)
    
    expected_result = y0 * (1 + dt) ** numSteps  # Analytical solution
    assert abs(result - expected_result) < 1e-6
