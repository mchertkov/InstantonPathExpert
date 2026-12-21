"""Mean flow past a circular cylinder (radius 1, U_inf = 1) with a Föppl pair of attached eddies, slip wall."""
import numpy as np
from scipy.optimize import fsolve

def foppl(x1):
    """Equilibrium (y1, Gamma) of the upper vortex at abscissa x1 (Gamma<0: clockwise); lower vortex is the mirror image."""
    def vel_on_1(y1, G):
        z1 = x1 + 1j * y1; z2 = np.conj(z1); G2 = -G
        w = 1 - 1 / z1**2
        w += -1j * G / (2 * np.pi) * (-1 / (z1 - 1 / np.conj(z1)))          # own image only
        w += -1j * G2 / (2 * np.pi) * (1 / (z1 - z2) - 1 / (z1 - 1 / np.conj(z2)))
        return w
    def F(v):
        w = vel_on_1(v[0], v[1]); return [w.real, w.imag]
    y1, G = fsolve(F, [0.6 * (x1 - 0.5), -2.0])
    return y1, G

if __name__ == "__main__":
    for x1 in (1.3, 1.5, 1.8, 2.2):
        y1, G = foppl(x1)
        # surface tangential speed and separation angle
        th = np.linspace(0, np.pi, 20001); z = np.exp(1j * th)
        z1 = x1 + 1j * y1; z2 = np.conj(z1)
        w = 1 - 1 / z**2 - 1j * G / (2 * np.pi) * (1 / (z - z1) - 1 / (z - 1 / np.conj(z1))) + 1j * G / (2 * np.pi) * (1 / (z - z2) - 1 / (z - 1 / np.conj(z2)))
        ut = (np.conj(w) * np.conj(1j * z)).real     # tangential velocity (counterclockwise positive)
        sgn = np.where(np.diff(np.sign(ut)) != 0)[0]
        print(f"x1={x1}: y1={y1:.3f} Gamma={G:.3f} surface zeros at deg {np.degrees(th[sgn]).round(1)}")
