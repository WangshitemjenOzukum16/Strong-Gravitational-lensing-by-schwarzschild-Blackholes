import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

# Given constant 2M/D
k = 2.28e-11

# 1) Invert sinθ relation to get x0(theta)
def x0_from_theta(theta):
    def f(x0):
        return np.sin(theta) - k * x0 / np.sqrt(1 - 1/x0)
    return brentq(f, 1.5000001, 1e6)

# 2) Deflection integrand with guard
def defl_integrand(x, x0):
    arg = (x/x0)**2 * (1 - 1/x0) - (1 - 1/x)
    return 1.0/(x*np.sqrt(arg)) if arg > 0 else 0.0

# 3) Full deflection α̂(x0)
def alpha_hat(x0):
    lower = x0 * (1 + 1e-8)
    I, _ = quad(defl_integrand, lower, np.inf, args=(x0,), epsabs=1e-7, epsrel=1e-7, limit=200)
    return 2*I - np.pi

# Convert microarcseconds to radians
def muas_to_rad(muas):
    return muas * 1e-6 / 206265

# θ range in μas for the region 12.23 to 12.28
theta_us = np.linspace(12.23, 12.28, 300)
theta_rad = muas_to_rad(theta_us)

# compute α_lens (dimensionless)
alpha_lens = np.array([0.5*(np.tan(th) + np.tan(alpha_hat(x0_from_theta(th)) - th)) for th in theta_rad])

# horizontal lines at ±tan(0.075)
tan_beta = np.tan(0.075)
y_lines = np.array([tan_beta, -tan_beta])


# find intersections
sig = alpha_lens[:, None] - y_lines
idx = np.where((sig[:-1] * sig[1:]) < 0)
intersections = []
for j in range(len(y_lines)):
    for i in idx[0][idx[1] == j]:
        x1, x2 = theta_us[i], theta_us[i+1]
        y1, y2 = alpha_lens[i], alpha_lens[i+1]
        yl = y_lines[j]
        # Linear interpolation for intersection
        t = (yl - y1) / (y2 - y1)
        xi = x1 + t * (x2 - x1)
        intersections.append((xi, yl))

# Plot
# No additional code needed here; plotting starts below.
plt.figure(figsize=(8,5))
plt.plot(theta_us, alpha_lens, color='purple', label=r'$\alpha_{\rm lens}(\theta)$')
for y0 in y_lines:
    plt.axhline(y0, color='gray', linestyle='--', label=f'y={y0:.5f}')
for xi, y0 in intersections:
    plt.plot(xi, y0, 'ro')
    plt.text(xi, y0, f'  ({xi:.3f}, {y0:.3f})', color='red')
plt.xlim(12.23,12.28)
plt.xlabel('θ (μas)')
plt.ylabel(r'$\alpha_{\rm lens}$ (dimensionless)')
plt.title('Lens Deflection vs θ with intersections at ±tan(β)')
plt.legend()
plt.grid(True)
plt.show()
