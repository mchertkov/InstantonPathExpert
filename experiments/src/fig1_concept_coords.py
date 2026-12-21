"""Coordinates of the schematic instantons and Gaussian tubes in panel (c) of Fig. 1 (paper/fig_overview.tex).

Purely illustrative: two branches that share a trunk up to a decision time and then bend to an upper and a lower
target window; the tube half-width swells mid-route. Prints the four TikZ coordinate lists.
Run: python fig1_concept_coords.py
"""
import numpy as np

X0, XD, XE, Y0, DY = 0.35, 2.0, 4.95, 2.95, 1.05


def centre(x, side):
    u = np.clip((x - XD) / (XE - XD), 0, 1)
    return Y0 + side * DY * (1 - np.cos(np.pi * u)) / 2


def half_width(x):
    t = (x - X0) / (XE - X0)
    return 0.05 + 0.30 * np.sin(np.pi * t)


def fmt(a, b):
    return " ".join(f"({p:.3f},{q:.3f})" for p, q in zip(a, b))


if __name__ == "__main__":
    xs = np.linspace(X0, XE, 24)
    for side, name in [(1, "upper"), (-1, "lower")]:
        y = centre(xs, side)
        w = half_width(xs)
        print(f"% {name} instanton\n{fmt(xs, y)}")
        print(f"% {name} tube\n{fmt(np.r_[xs, xs[::-1]], np.r_[y + w, (y - w)[::-1]])}")
