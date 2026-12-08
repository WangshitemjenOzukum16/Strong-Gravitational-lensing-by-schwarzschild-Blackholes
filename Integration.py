'''import numpy as np
from scipy import integrate

def deflection_scipy(x0, eps=1e-2):
    """
    Compute 2∫[x0→∞] dx / (x*√A(x)) – π
    by splitting at x0+eps and using quad’s adaptive Gauss–Kronrod.
    Returns (angle, error_estimate).
    """
    def A(x):
        return (x/x0)**2 * (1 - 1/x0) - (1 - 1/x)
    def f(x):
        return 1.0 / (x * np.sqrt(A(x)))

    # small interval to capture the 1/√(x−x0) behavior
    I_near, err_near = integrate.quad(
        f, x0, x0 + eps,
        epsabs=1e-9, epsrel=1e-9
    )
    # tail to infinity
    I_far, err_far   = integrate.quad(
        f, x0 + eps, np.inf,
        epsabs=1e-9, epsrel=1e-9
    )

    alpha = 2*(I_near + I_far) - np.pi
    err   = 2*(err_near + err_far)
    return alpha, err

if __name__ == "__main__":
    x0 = 1.6
    alpha, err = deflection_scipy(x0)
    print(f"[SciPy]  Deflection angle for x0={x0}: {alpha} ± {err}") '''

import numpy as np
from scipy import integrate

def compute_deflection_angle(x0, eps=1e-6):
    """
    Compute the deflection angle for light near a Schwarzschild black hole.
    
    Parameters:
    - x0: Closest approach parameter (must be > 3/2 for convergence).
    - eps: Small offset to avoid singularity if x0 = 3/2.
    
    Returns:
    - deflection_angle: Total deflection angle (radians).
    """
    # Avoid x0 = 3/2 exactly (singularity)
    x0 = max(x0, 1.5 + eps)
    
    # Integrand after substitution t = sqrt(x - x0)
    def transformed_integrand(t):
        x = x0 + t**2
        term1 = (x / x0)**2 * (1 - 1/x0)
        term2 = (1 - 1/x)
        numerator = term1 - term2
        denominator = x * np.sqrt(numerator)
        return 2 * t / denominator  # Jacobian included
    
    # Compute the integral
    result, error = integrate.quad(
        transformed_integrand,
        0, np.inf,
        epsabs=1e-8, epsrel=1e-6,
        limit=500  # Increase limit for convergence
    )
    
    deflection_angle = 2 * result - np.pi
    return deflection_angle

# Example usage
x0 = 1.5001  # Slightly above 3/2 to ensure convergence
deflection = compute_deflection_angle(x0)
print(f"Deflection angle for x0 = {x0:.5f}: {deflection:.6f} radians")
