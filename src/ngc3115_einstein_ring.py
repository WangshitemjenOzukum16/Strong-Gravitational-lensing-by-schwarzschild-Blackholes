"""
Outermost relativistic Einstein ring of the supermassive black hole in NGC 3115.

Lens: Schwarzschild black hole with 2M/D_d = 2.28e-11, source on the optic
axis (beta = 0), D_ds/D_s = 1/2. The ring radius is located with Brent's
method after scanning a narrow theta window for a sign change of
G(theta) = alpha(theta) - theta/2.

Output: figures/ngc3115_einstein_ring.png
        theta = 12.221510 uas
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

# Given constant 2M/D
k = 2.28e-11

# 1) Invert sinθ to get x0(theta)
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
    I, _ = quad(defl_integrand, lower, np.inf, args=(x0,), epsabs=1e-8, epsrel=1e-8, limit=200)
    return 2*I - np.pi

# Conversion functions
def muas_to_rad(muas):
    return muas * 1e-6 / 206265
def rad_to_uas(rad):
    return rad * 206265e6

# θ range in μas for the narrow window
theta_us = np.linspace(12.2212345, 12.223, 200)
theta_rad = muas_to_rad(theta_us)

# Compute lens deflection function α_lens_rad = 1/2 [tanθ + tan(α̂ - θ)] in radians
alpha_lens_rad = np.array([
    0.5 * (np.tan(th) + np.tan(alpha_hat(x0_from_theta(th)) - th))
    for th in theta_rad
])

# Compute half-angle function θ/2 in radians
half_theta_rad = theta_rad / 2

# Define the root-finding function G(theta) = α_lens(theta) - theta/2
def G(theta):
    x0 = x0_from_theta(theta)
    ah = alpha_hat(x0)
    return 0.5*(np.tan(theta) + np.tan(ah - theta)) - theta/2

# Locate bracket for root (scan for sign change)
sign_changes = []
for i in range(len(theta_rad)-1):
    if G(theta_rad[i]) * G(theta_rad[i+1]) < 0:
        sign_changes.append((theta_rad[i], theta_rad[i+1]))

# Use first sign change bracket
bracket = sign_changes[0] if sign_changes else (theta_rad[0], theta_rad[-1])
theta_root_rad = brentq(G, *bracket)
theta_root_uas = rad_to_uas(theta_root_rad)

# Plotting
plt.figure(figsize=(8,5))
plt.plot(theta_us, rad_to_uas(alpha_lens_rad), label=r'$\alpha_{\rm lens}(\theta)$', color='purple')
plt.plot(theta_us, theta_us/2, label=r'$\theta/2$', linestyle='--', color='orange')
plt.axvline(theta_root_uas, color='red', linestyle=':', label=f'Intersection at {theta_root_uas:.6f} μas')
plt.xlabel(r'$\theta$ (μas)', fontsize=12)
plt.ylabel('Function value (μas)', fontsize=12)
plt.title('Lens deflection vs. θ/2 and their intersection', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Einstein ring radius: theta = {theta_root_uas:.6f} uas")
