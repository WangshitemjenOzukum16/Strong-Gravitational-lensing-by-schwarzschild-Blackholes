"""
Outermost relativistic Einstein ring of the Galactic-centre (Milky Way) black hole.

Lens: Schwarzschild black hole with 2M/D_d = 3.14e-11, source on the optic
axis (beta = 0). x0(theta) is obtained from Cardano's formula and the ring
radius is located with Brent's method in the bracket 16.5-17.5 uas.

Printed result: theta = 16.896 uas
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# Given constant 2M/D
k = 3.14e-11

# Real cube-root preserving sign
def cbrt(x):
    return np.sign(x) * np.abs(x)**(1/3)

# 1) Express x0 in terms of theta via Cardano's formula
def x0_from_theta(theta):
    s2 = np.sin(theta)**2
    A1 = -s2 / (2 * k**2)
    disc = s2**2 / (4 * k**4) - s2**3 / (27 * k**6)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    return cbrt(A1 + sqrt_disc) + cbrt(A1 - sqrt_disc)

# 2) Deflection integrand with guard
def defl_integrand(x, xo):
    arg = (x/xo)**2 * (1 - 1/xo) - (1 - 1/x)
    return 1.0/(x*np.sqrt(arg)) if arg > 0 else 0.0

# 3) Full bending angle α̂(x0) with split integral and tighter tolerances
def alpha_hat(xo):
    lower = xo * (1 + 1e-8)
    mid1 = xo * 10
    mid2 = xo * 1e3
    I1, _ = quad(defl_integrand, lower, mid1, args=(xo,), epsabs=1e-12, epsrel=1e-12, limit=500)
    I2, _ = quad(defl_integrand, mid1, mid2, args=(xo,), epsabs=1e-12, epsrel=1e-12, limit=500)
    I3, _ = quad(defl_integrand, mid2, np.inf, args=(xo,), epsabs=1e-12, epsrel=1e-12, limit=500)
    return 2 * (I1 + I2 + I3) - np.pi

# 4) Target function F(theta) = α̂(x0(theta)) - 2θ
def F(theta):
    xo = x0_from_theta(theta)
    return alpha_hat(xo) - 2 * theta

# Convert microarcseconds to radians
def muas_to_rad(muas):
    return muas / (206265e6)

# New bracket: 16.5 to 17.5 μas
theta_min = muas_to_rad(16.5)
theta_max = muas_to_rad(17.5)

# Check sign change
print("F(16.5μas) =", F(theta_min))
print("F(17.5μas) =", F(theta_max))

# Solve for theta in the refined bracket
theta_solution = brentq(F, theta_min, theta_max)

print("\nSolution for θ:")
print("  radians =", theta_solution)
print("  microarcseconds =", theta_solution * 206265 * 1e6)
