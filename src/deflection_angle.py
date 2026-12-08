"""
Exact light-deflection angle for a Schwarzschild black hole.

    alpha_hat(x0) = 2 * Int_{x0}^{inf} dx / ( x * sqrt[(x/x0)^2 (1 - 1/x0) - (1 - 1/x)] ) - pi

with x = r/2M and x0 = r0/2M (r0 = closest approach). The substitution
t = sqrt(x - x0) removes the integrable singularity at x = x0 before the
integral is evaluated with SciPy's adaptive quadrature. The angle diverges
at the photon sphere, x0 = 3/2 (r0 = 3M).
"""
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

if __name__ == "__main__":
    # Example usage
    x0 = 1.5001  # Slightly above 3/2 to ensure convergence
    deflection = compute_deflection_angle(x0)
    print(f"Deflection angle for x0 = {x0:.5f}: {deflection:.6f} radians")
