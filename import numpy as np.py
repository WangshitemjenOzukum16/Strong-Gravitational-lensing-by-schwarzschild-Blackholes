import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# =============================================
# Parameters (Galactic Black Hole)
# =============================================
M = 2.8e6 * 1.4766  # Mass in km (1 M☉ ≈ 1.4766 km)
D_d = 8.5 * 3.086e16  # 8.5 kpc → km
M_over_Dd = M / D_d  # ≈ 1.57e-11 (dimensionless)
Dds_Ds = 0.5  # Lens halfway between observer and source
beta_rad = 0.075  # Source position (radians)

# Unit conversions
MUAS_TO_RAD = np.pi / (180 * 3600 * 1e6)  # 1 μas → radians

# =============================================
# Corrected Core Functions (Newton-Raphson Only)
# =============================================
def theta_to_x0(theta_muas):
    """Convert θ (μas) to x₀ = r₀/(2M) using Newton-Raphson"""
    theta_rad = theta_muas * MUAS_TO_RAD
    J = D_d * np.sin(theta_rad)  # Impact parameter
    
    # Newton-Raphson for x₀ (initial guess near photon sphere)
    x0 = 1.5  # Initial guess (photon sphere at x₀=1.5)
    for _ in range(50):
        f = 2*M * x0 / np.sqrt(1 - 1/x0) - J
        dfdx = (2*M * (2*x0 - 3)) / (2 * (x0 - 1)**1.5)
        x0 -= f / dfdx
        if abs(f) < 1e-12:
            break
    return x0

def deflection_angle(x0):
    """Compute α̂ with stabilized integration"""
    def integrand(x):
        expr = (x/x0)**2 * (1 - 1/x0) - (1 - 1/x)
        return 1 / (x * np.sqrt(np.clip(expr, 1e-15, None)))
    
    # Split integral to avoid divergence
    integral_near, _ = quad(integrand, x0, x0 + 1000, epsabs=1e-12, epsrel=1e-12, limit=10000)
    integral_far = 1 / np.sqrt(1 - 1/x0)  # Asymptotic term
    return 2*(integral_near + integral_far) - np.pi

def compute_alpha(theta_muas):
    """Calculate α = 0.5[tanθ + tan(α̂ - θ)]"""
    theta_rad = theta_muas * MUAS_TO_RAD
    x0 = theta_to_x0(theta_muas)
    alpha_hat = deflection_angle(x0)
    return 0.5 * (np.tan(theta_rad) + np.tan(alpha_hat - theta_rad))

# =============================================
# Generate Data (θ = 16.88 to 16.9 μas)
# =============================================
theta_muas = np.linspace(16.88, 16.9, 1000)
alpha_values = [compute_alpha(t) for t in theta_muas]

# Lines: tanθ ± tan(0.075 rad)
theta_rad = theta_muas * MUAS_TO_RAD
tan_beta = np.tan(0.075)
line_upper = np.tan(theta_rad) + tan_beta
line_lower = np.tan(theta_rad) - tan_beta

# Find intersections
crossing_upper = np.where(np.diff(np.sign(alpha_values - line_upper)))[0]
crossing_lower = np.where(np.diff(np.sign(alpha_values - line_lower)))[0]

# =============================================
# Plotting
# =============================================
plt.figure(figsize=(12, 6))

# α curve in red
plt.plot(theta_muas, alpha_values, 'r-', lw=2, 
         label=r'$\alpha = \frac{1}{2}[\tan\theta + \tan(\hat{\alpha}-\theta)]$')

# Upper/lower lines in blue
plt.plot(theta_muas, line_upper, 'b--', lw=1.5, label=r'$\tan\theta + \tan(0.075)$')
plt.plot(theta_muas, line_lower, 'b--', lw=1.5, label=r'$\tan\theta - \tan(0.075)$')

# Mark intersections
if len(crossing_upper) > 0:
    idx = crossing_upper[0]
    plt.scatter(theta_muas[idx], alpha_values[idx], s=100, c='k', marker='X',
                label=f'Upper: θ={theta_muas[idx]:.6f} μas', zorder=10)
if len(crossing_lower) > 0:
    idx = crossing_lower[0]
    plt.scatter(theta_muas[idx], alpha_values[idx], s=100, c='m', marker='X',
                label=f'Lower: θ={theta_muas[idx]:.6f} μas', zorder=10)

# Formatting
plt.xlabel(r'$\theta$ (microarcseconds)', fontsize=12)
plt.ylabel(r'$\alpha$', fontsize=12)
plt.title(r'Relativistic Lensing: $\alpha$ vs $\theta$ (16.88–16.9 μas)', fontsize=14)
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.xlim(16.88, 16.9)
plt.tight_layout()
plt.show()