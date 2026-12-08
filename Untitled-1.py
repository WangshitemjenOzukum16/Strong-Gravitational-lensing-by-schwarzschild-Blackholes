# -----------------------------------------------
#   Reproduce Fig. 2 of Virbhadra & Ellis (2000)
# -----------------------------------------------
import mpmath as mp, numpy as np, matplotlib.pyplot as plt
mp.mp.dps = 50                               # >40 is plenty

# ---------- constants for the Galactic BH lens ----------
M_over_D = 1.57e-11      # 2M / D_d     (dimensionless)
beta      = 0.075        # source angle β in radians
rad2muas  = 180*3600*1e6/mp.pi  # rad → μas

# ---------- helper 1: x0(θ) by solving the cubic ----------
def x0_from_theta(theta):
    S = (mp.sin(theta) / M_over_D)**2              # S = (sinθ/κ)^2
    # Cardano for x^3 - S x + S = 0  (only real root needed)
    p, q = -S, S
    D = (q/2)**2 + (p/3)**3                       # discriminant >0
    A = (-q/2 + mp.sqrt(D))**(1/3)
    B = (-q/2 - mp.sqrt(D))**(1/3)
    return A + B                                  # real root

# ---------- helper 2: exact deflection angle -----------
def alpha_hat(x0):
    f = lambda x: 1 / (x * mp.sqrt((x/x0)**2*(1-1/x0) - (1-1/x)))
    return 2*mp.quad(f, [x0, mp.inf]) - mp.pi     # Eq. (11)

# ---------- θ-grid in radians (15–18 μas) ---------------
theta_muas = np.linspace(15, 18, 6000)
theta_rad  = theta_muas / rad2muas

# ---------- evaluate everything on the grid -------------
alpha1, alpha2 = [], []
for th in theta_rad:
    x0  = x0_from_theta(th)
    ah  = alpha_hat(x0)
    alpha1.append(ah - 2*mp.pi)   # n=1
    alpha2.append(ah - 4*mp.pi)   # n=2
alpha1 = np.array(alpha1,float)*rad2muas
alpha2 = np.array(alpha2,float)*rad2muas
Lcurve = (np.tan(theta_rad) - np.tan(beta))*rad2muas

# -------------- PLOT ------------------------------------
plt.figure(figsize=(8,6))
plt.plot(theta_muas, alpha1,        label=r'$\hat\alpha-2\pi$')
plt.plot(theta_muas, alpha2,        label=r'$\hat\alpha-4\pi$')
plt.plot(theta_muas, Lcurve, 'k--', label=r'$\tan\theta-\tan\beta$')

plt.xlim(15, 18);  plt.ylim(-5e5, 5e5)
plt.xlabel(r'$\theta\ (\mu\mathrm{as})$');  plt.ylabel(r'$\alpha\ (\mu\mathrm{as})$')
plt.title('Relativistic deflection curves vs lens equation')
plt.grid(True);  plt.legend(); plt.tight_layout(); plt.show()


# Optional: keep window open in VS Code
# input("Press <Enter> to close")
