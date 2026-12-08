import numpy as np
import matplotlib.pyplot as plt

# --- conversion factors ---
arcsec_to_rad = np.pi / (180 * 3600)       # 1″ in radians
rad_to_muas   = (180 * 3600 * 1e6) / np.pi # 1 rad in μas

# --- given ---
beta_muas = 17.24
beta_rad  = beta_muas * 1e-6 * arcsec_to_rad

# --- θ sweep in μas ---
# Avoid values where tan(theta_rad) diverges (near pi/2)
theta_muas_max = (np.pi/2 - 0.01) / arcsec_to_rad / 1e6  # slightly less than pi/2 in μas
theta_muas = np.linspace(0, theta_muas_max, 1000)
theta_rad  = theta_muas * 1e-6 * arcsec_to_rad

# --- α(θ) in radians ---
alpha_rad = 0.5 * ( np.tan(theta_rad) + (np.tan(beta_rad) - theta_rad) )

# --- convert α to μas ---
alpha_muas = alpha_rad * rad_to_muas

# --- plot ---
plt.figure(figsize=(8, 5))
plt.plot(theta_muas, alpha_muas, linewidth=2)
plt.xlabel(r'$\theta\ \mathrm{(μas)}$', fontsize=14)
plt.ylabel(r'$\alpha(\theta)\ \mathrm{(μas)}$', fontsize=14)
plt.title(
    rf'$\alpha=\tfrac12\bigl(\tan\theta + (\tan\beta - \theta)\bigr)\,,\ '
    rf'\beta={beta_muas}\,\mathrm{{μas}}$',
    fontsize=12
)
plt.grid(True)
plt.xlim(0, 100)
plt.ylim(alpha_muas.min(), alpha_muas.max())
plt.tight_layout()
plt.show()
