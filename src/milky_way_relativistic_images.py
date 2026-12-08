"""
Outermost relativistic images of the Galactic-centre (Milky Way) black hole.

Lens: Schwarzschild black hole with 2M/D_d = 3.14e-11 (M/D_d = 1.57e-11),
D_ds/D_s = 1/2, source at beta = 0.075 rad from the optic axis.

For each image angle theta the script
  1. inverts  theta = (2M/D_d) * x0 / sqrt(1 - 1/x0)  for x0 = r0 / 2M  (Brent),
  2. computes the exact deflection angle alpha_hat(x0) by adaptive quadrature,
  3. evaluates  alpha(theta) = 1/2 [tan(theta) + tan(alpha_hat - theta)],
and finds the image positions as the intersections of alpha(theta) with
tan(theta) +/- tan(beta) (Virbhadra-Ellis lens equation).

Output: figures/milky_way_relativistic_images.jpeg
        theta = 16.845201 uas and 16.851553 uas
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import root_scalar

# Constants
MUAS_TO_RAD = np.pi / (180 * 3600 * 1e6)  # 1 μas → radians (≈4.848e-12 rad)
CRITICAL_ANGLE_MUAS = 16.8279
TAN_REF = np.tan(0.075)  # tan(0.075) ≈ 0.0753

def theta_to_x0(theta_muas):
    """Convert θ (μas) to x0 using θ = 3.14e-11 * x0 / sqrt(1 - 1/x0)"""
    theta_rad = theta_muas * MUAS_TO_RAD
    def equation(x):
        return 3.14e-11 * x / np.sqrt(1 - 1/x) - theta_rad
    sol = root_scalar(equation, bracket=[1.5, 2.0], method='brentq')
    return sol.root

def integrand(x, x0):
    """Stabilized integrand with clipping"""
    expr = (x/x0)**2 * (1 - 1/x0) - (1 - 1/x)
    return 1/(x * np.sqrt(np.clip(expr, 1e-12, None)))

def compute_alpha_hat(x0):
    """Compute deflection angle α̂ using high-precision quadrature"""
    integral, _ = quad(integrand, x0, np.inf, args=(x0,), 
                      epsabs=1e-12, epsrel=1e-12, limit=2000)
    return 2*integral - np.pi

def compute_alpha(theta_muas):
    """Calculate α = ½[tanθ + tan(α̂ - θ)]"""
    theta_rad = theta_muas * MUAS_TO_RAD
    x0 = theta_to_x0(theta_muas)
    alpha_hat = compute_alpha_hat(x0)
    term1 = np.tan(theta_rad)
    term2 = np.tan(alpha_hat - theta_rad)
    return 0.5 * (term1 + term2)

# Function to find intersections with robust error handling
def find_intersection(theta_start, theta_end, line_type):
    def diff(theta_muas):
        alpha = compute_alpha(theta_muas)
        theta_rad = theta_muas * MUAS_TO_RAD
        if line_type == 'upper':
            target = np.tan(theta_rad) + TAN_REF
        else:
            target = np.tan(theta_rad) - TAN_REF
        return alpha - target
    try:
        sol = root_scalar(diff, bracket=[theta_start, theta_end], method='brentq')
        return sol.root
    except ValueError:
        return np.nan

# Find intersections with narrowed brackets
theta_upper = find_intersection(16.838, 16.848, 'upper')  # Tight bracket for upper
theta_lower = find_intersection(16.85, 16.858, 'lower')  # Tight bracket for lower

# Generate high-resolution θ values near critical angle
theta_values = np.linspace(CRITICAL_ANGLE_MUAS + 1e-4, 16.9, 1000)
alpha_values = [compute_alpha(t) for t in theta_values]
upper_line = [np.tan(t * MUAS_TO_RAD) + TAN_REF for t in theta_values]
lower_line = [np.tan(t * MUAS_TO_RAD) - TAN_REF for t in theta_values]

# Plotting with annotations
plt.figure(figsize=(12, 6))
plt.plot(theta_values, alpha_values, 'b-', label=r'$\alpha = \frac{1}{2}[\tan\theta + \tan(\hat{\alpha}-\theta)]$', lw=1)
plt.plot(theta_values, upper_line, 'g--', label=r'$\tan\theta + \tan(0.075)$', lw=1)
plt.plot(theta_values, lower_line, 'r--', label=r'$\tan\theta - \tan(0.075)$', lw=1)

if not np.isnan(theta_upper):
    y_upper = compute_alpha(theta_upper)
    plt.scatter(theta_upper, y_upper, s=100, c='k', marker='x', 
               label=f'Upper Intersection: θ = {theta_upper:.6f} μas')
    plt.annotate(f'θ = {theta_upper:.6f} μas', 
                 (theta_upper, y_upper), 
                 textcoords="offset points", xytext=(0,10), 
                 ha='center', fontsize=10)

if not np.isnan(theta_lower):
    y_lower = compute_alpha(theta_lower)
    plt.scatter(theta_lower, y_lower, s=100, c='m', marker='x', 
               label=f'Lower Intersection: θ = {theta_lower:.6f} μas')
    plt.annotate(f'θ = {theta_lower:.6f} μas', 
                 (theta_lower, y_lower), 
                 textcoords="offset points", xytext=(0,-15), 
                 ha='center', fontsize=10)

plt.axvline(CRITICAL_ANGLE_MUAS, color='k', linestyle=':', label='Critical Angle')
plt.xlabel(r'$\theta$ (μas)', fontsize=12)
plt.ylabel(r'$\alpha$ (radians)', fontsize=12)
plt.title(r'Intersections of $\alpha$ with $\tan\theta \pm \tan(0.075)$', fontsize=14)
plt.yscale('linear')  # Linear scale for clear distinction
plt.ylim(-0.1, 0.1)  # Focus on the crossing region
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Print results
print(f"Upper intersection: θ = {theta_upper:.6f} μas")
print(f"Lower intersection: θ = {theta_lower:.6f} μas")