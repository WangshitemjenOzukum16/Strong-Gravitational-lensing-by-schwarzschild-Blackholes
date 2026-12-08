# Strong Gravitational Lensing by Schwarzschild Black Holes

A numerical study of strong-field gravitational lensing by Schwarzschild black holes. The code solves for the exact light-deflection angle and the Virbhadra–Ellis lens equation using adaptive quadrature and root finding. It locates the outermost **relativistic images** and **relativistic Einstein rings** of the supermassive black holes at the centre of the Milky Way and of NGC 3115, and compares them with published values.

*Computational Physics course project, UG BS (3rd year), April 2025. [Presentation slides (PDF)](docs/presentation.pdf)*

![Relativistic images of the Galactic-centre black hole](figures/milky_way_relativistic_images.jpeg)
<sub>**Figure 1.** Galactic-centre black hole: the lens function $\alpha(\theta)$ (blue) crosses $\tan\theta \pm \tan\beta$ (dashed) just outside the critical angle. The crossings are the outermost relativistic images.</sub>

## Background

Gravitational lensing is the deflection of light by the curvature of spacetime around a massive object. Here the lens is a black hole. A light ray that passes close to the photon sphere ($r = 3M$) can wind around the black hole once, twice or many times before it reaches the observer. Images formed by light bent through more than $3\pi/2$ are called *relativistic images*. Rings formed by light bent through more than $2\pi$ are called *relativistic Einstein rings*.

| | Weak-field lensing | Strong-field lensing |
|---|---|---|
| Photon path | Far from the photon sphere | Close to the photon sphere |
| Impact parameter | $b > 3\sqrt{3}\,M$ | $b \approx 3\sqrt{3}\,M$ |
| Lens equation | $\beta = \theta - \frac{D_{ds}}{D_s}\,\hat{\alpha}$ | $\tan\beta = \tan\theta - \frac{D_{ds}}{D_s}\left[\tan\theta + \tan(\hat{\alpha}-\theta)\right]$ |
| Angular scale | Arcseconds | Microarcseconds (μas) |
| Images | Two (primary and secondary) | In principle, infinitely many relativistic images |

The symbols are:

- $\beta$: angular position of the source
- $\theta$: angular position of the image
- $\hat\alpha$: deflection angle
- $D_d$: observer–lens distance
- $D_s$: observer–source distance
- $D_{ds}$: lens–source distance

## Formulation

All equations use units with $G = c = 1$. The Schwarzschild spacetime is described by the line element

```math
ds^2 = \left(1-\frac{2M}{r}\right)dt^2 - \left(1-\frac{2M}{r}\right)^{-1}dr^2 - r^2\left(d\vartheta^2 + \sin^2\vartheta\,d\phi^2\right).
```

A light ray whose closest distance of approach is $r_0$ has impact parameter $J = r_0/\sqrt{1-2M/r_0}$ and is deflected by

```math
\hat{\alpha}(r_0) = 2\int_{r_0}^{\infty} \frac{dr}{r\sqrt{\left(\frac{r}{r_0}\right)^2\left(1-\frac{2M}{r_0}\right) - \left(1-\frac{2M}{r}\right)}} - \pi .
```

With the substitution $x = r/2M$, $x_0 = r_0/2M$, the deflection angle and the image angle become

```math
\hat{\alpha}(x_0) = 2\int_{x_0}^{\infty} \frac{dx}{x\sqrt{\left(\frac{x}{x_0}\right)^2\left(1-\frac{1}{x_0}\right) - \left(1-\frac{1}{x}\right)}} - \pi,
\qquad
\sin\theta = \frac{J}{D_d} = \frac{2M}{D_d}\,\frac{x_0}{\sqrt{1-1/x_0}} .
```

The integral has no closed form. It diverges at the photon sphere, $x_0 = 3/2$, which sets the smallest possible image angle, $\theta_{\rm crit}$.

For a lens halfway between observer and source ($D_{ds}/D_s = 1/2$), the lens equation becomes

```math
\alpha(\theta) \equiv \frac{1}{2}\left[\tan\theta + \tan(\hat{\alpha}-\theta)\right] = \tan\theta \mp \tan\beta .
```

The image positions are where $\alpha(\theta)$ meets the curves $\tan\theta \mp \tan\beta$. The upper sign gives the image on the same side as the source, and the lower sign gives the image on the opposite side. Relativistic Einstein rings are the solutions for $\beta = 0$.

## Numerical method

The code solves the deflection integral and the lens equation numerically, in four steps.

1. **Geometry.** The lens sits halfway between source and observer ($D_{ds}/D_s = 0.5$). The source is placed at $\beta = 0.075$ rad from the optic axis, though any value can be used.
2. **Closest approach from image angle.** For each $\theta$, the relation $\sin\theta = (2M/D_d)\,x_0/\sqrt{1-1/x_0}$ is inverted for $x_0 > 3/2$.
3. **Deflection angle.** $\hat\alpha(x_0)$ is computed over $[x_0, \infty)$ with an adaptive Gauss–Kronrod integrator (`scipy.integrate.quad`). The integrand has an integrable $1/\sqrt{x - x_0}$ singularity at the lower limit. `deflection_angle.py` removes it with the substitution $t = \sqrt{x - x_0}$.
4. **Lens equation.** The image angles are the roots of $\alpha(\theta) - (\tan\theta \mp \tan\beta)$, found with Brent's method (`scipy.optimize.brentq`).

## Results

| Lens | $M/D_d$ | $\theta_{\rm crit}$ | Outermost relativistic images ($\beta = 0.075$ rad) | Outermost relativistic Einstein ring ($\beta = 0$) |
|---|---|---|---|---|
| Milky Way (Galactic centre) | $1.57\times10^{-11}$ | 16.828 μas | 16.8452 μas, 16.8516 μas | 16.896 μas |
| NGC 3115 | $1.14\times10^{-11}$ | 12.218 μas | 12.232 μas, 12.236 μas | 12.2215 μas |

Because the light is bent so strongly, the relativistic images form very close to the optic axis: about 17 μas for the Milky Way and about 12 μas for NGC 3115.

![Relativistic images of the NGC 3115 black hole](figures/ngc3115_relativistic_images.jpeg)
<sub>**Figure 2.** NGC 3115: the lens function crosses $\pm\tan\beta$ at the outermost relativistic images, θ = 12.232 μas and 12.236 μas.</sub>

![Relativistic Einstein ring of the NGC 3115 black hole](figures/ngc3115_einstein_ring.png)
<sub>**Figure 3.** NGC 3115, source on the optic axis ($\beta = 0$): solution for the outermost relativistic Einstein ring, θ = 12.221510 μas.</sub>

### Comparison with Virbhadra & Ellis (2000)

The values for the Galactic-centre black hole are compared with those reported by Virbhadra & Ellis (2000):

| Galactic-centre black hole | Virbhadra & Ellis (2000) | This work |
|---|---|---|
| Outermost relativistic images | 16.877 μas, 16.898 μas | 16.8452 μas, 16.8516 μas |
| Outermost relativistic Einstein ring | 16.898 μas | 16.896 μas |

## Conclusions

- Built a numerical lensing framework for strong-field light deflection near Schwarzschild black holes.
- The relativistic images form very close to the optic axis, because light is bent through very large angles near the photon sphere.
- Observing relativistic images would probe the Schwarzschild geometry close to the event horizon. Such an observation would strongly support the black-hole interpretation of the lensing object.

## Repository structure

```
.
├── src/
│   ├── deflection_angle.py               # exact deflection angle α̂(x0)
│   ├── milky_way_relativistic_images.py  # Galactic centre: relativistic images (Fig. 1)
│   ├── milky_way_einstein_ring.py        # Galactic centre: relativistic Einstein ring
│   ├── ngc3115_relativistic_images.py    # NGC 3115: relativistic images (Fig. 2)
│   └── ngc3115_einstein_ring.py          # NGC 3115: relativistic Einstein ring (Fig. 3)
├── figures/                              # plots produced by the scripts
├── docs/
│   └── presentation.pdf                  # project presentation
└── requirements.txt
```

## Running the code

The code needs Python 3 with NumPy, SciPy and Matplotlib. Install them with:

```bash
pip install -r requirements.txt
```

Each script runs on its own. It prints the angles it finds and, for the plotting scripts, opens the figure. For example:

```bash
python src/milky_way_relativistic_images.py
```

Every script finishes within a few seconds.

## References

1. K. S. Virbhadra and G. F. R. Ellis, *Schwarzschild black hole lensing*, [arXiv:astro-ph/9904193](https://arxiv.org/abs/astro-ph/9904193). This is the main reference for the lens equation and the Galactic-centre values.

Further reading:

2. V. Bozza, S. Capozziello, G. Iovane and G. Scarpetta, *Strong field limit of black hole gravitational lensing*, [arXiv:gr-qc/0102068](https://arxiv.org/abs/gr-qc/0102068).
3. B. Szafraniec and J. F. Harford, *A simple model of a gravitational lens from geometric optics*, Am. J. Phys. **92**, 878–884 (2024), [doi:10.1119/5.0157513](https://doi.org/10.1119/5.0157513).

## Author

**Wangshitemjen Ozukum**: sole author and contributor ([@WangshitemjenOzukum16](https://github.com/WangshitemjenOzukum16)).
