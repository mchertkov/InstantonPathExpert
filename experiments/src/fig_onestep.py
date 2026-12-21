"""Pedagogical figure: one Euler step of the reference and of two experts; their reference-based product."""
import numpy as np
from common import *
eps, s0, mu, tau, dt = 1.0, 0.3, 1.0, 0.5, 0.15
def bk(x, m): return -eps * (x - m) / (s0**2 + eps * tau)
def K(xp, x, b): return np.exp(-(xp - x - b * dt)**2 / (2 * eps * dt)) / np.sqrt(2 * np.pi * eps * dt)
x0 = 0.35; xp = np.linspace(-1.6, 2.0, 600)
b1, b2 = bk(x0, -mu), bk(x0, mu)
K0, K1, K2 = K(xp, x0, 0), K(xp, x0, b1), K(xp, x0, b2)
Kt = K0 * (K1 / K0) * (K2 / K0)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5)); fig.subplots_adjust(wspace=0.35)
ax = axs[0]
ax.plot(xp, K0, color=MUTED, lw=1.2, label=r"reference $K_0$")
ax.plot(xp, K1, color=C[0], lw=1.4, label=r"expert 1 $K_1$ (target $-\mu$)")
ax.plot(xp, K2, color=C[1], lw=1.4, label=r"expert 2 $K_2$ (target $+\mu$)")
ax.fill_between(xp, Kt, color=C[2], alpha=0.35, label=r"product $K_0\frac{K_1}{K_0}\frac{K_2}{K_0}$")
ax.axvline(x0, color=INK, lw=0.6, ls=":"); ax.text(x0 + 0.05, 0.93, "departure $x$", fontsize=7)
ax.set_xlabel("arrival $x'$"); ax.set_ylabel("density"); ax.set_title("one step, two experts")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.4); panel_label(ax, "a")
ax = axs[1]
xs = np.linspace(-2, 2, 400)
mass = np.exp((bk(xs, -mu) * bk(xs, mu) / eps) * dt)          # integral of the unnormalized product
ax.plot(xs, mass, color=C[2], lw=1.6)
ax.axhline(1, color=INK, lw=0.7)
for m in (-mu, mu): ax.axvline(m, color=MUTED, lw=0.6, ls="--")
ax.text(0, 1.6, "between the targets\nexperts pull apart:\nmass $<1$", fontsize=7, ha="center")
ax.text(1.45, 2.9, "outside, experts\nagree: mass $>1$", fontsize=7, ha="center")
ax.set_xlabel("departure $x$"); ax.set_ylabel(r"mass $=e^{-V(x)\Delta t}$"); ax.set_title("the seed of the correction potential")
panel_label(ax, "b")
save(fig, "fig_onestep")
