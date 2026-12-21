"""E2 (revised): tracers past a circular cylinder with a Föppl pair of attached eddies.
Two cameras: A centred on the upper separation point, B on the upper eddy; local consensus with a disagreement
penalty in their overlap (the upper shear layer). Noise proportional to local flow intensity (with a floor).
Slip (reflecting) wall at r = 1. Query: capture in either eddy core at time T ('or' of two targets)."""
import numpy as np, jax, jax.numpy as jnp
from scipy.sparse import diags, csr_matrix, identity
from scipy.sparse.linalg import splu
from flow_model import foppl
jax.config.update("jax_enable_x64", True)

X1 = 1.8
Y1, GAM = foppl(X1)                         # upper eddy centre (X1, Y1), circulation GAM < 0
DEL = 0.6                                   # vortex core radius (Lamb-like regularization of the point vortices)
VUP, VLO = np.array([X1, Y1]), np.array([X1, -Y1])
THS = np.radians(49.5); SEP = np.array([np.cos(THS), np.sin(THS)])      # upper separation point (measured, see sep_point())
CAM_A, CAM_B = SEP * 1.15, VUP                                          # camera centres (upper side)
MID = 0.5 * (CAM_A + CAM_B)
FLIP = np.array([1.0, -1.0])                                             # mirror image for the lower side

class Flow:
    def __init__(self, b=0.0, s=1.0, sig0=0.08, alpha=0.22, T=8.0, N=800, rt=0.18, x0=(-3.0, 0.0), ell=0.15, target="eddy", q=0.5, w=0.05, centers=None, blo=None):
        self.q, self.w = q, w
        self.blo = b if blo is None else blo
        self.b, self.s, self.sig0, self.alpha, self.rt, self.ell = b, s, sig0, alpha, rt, ell
        self.T, self.N, self.d, self.m = T, N, 2, 2
        self.x0 = jnp.array(x0)
        self.target = target
        cu, cl = (VUP, VLO) if centers is None else (np.asarray(centers), np.asarray(centers) * np.array([1, -1]))
        self.cu, self.cl = cu, cl
        if target == "bump": self.logg_list = [self._lg(cu), self._lg(cl)]
        else: self.logg_list = [self._lgpsi(+1), self._lgpsi(-1)]
    # mean flow ---------------------------------------------------------------------
    @staticmethod
    def U(x):
        z = x[0] + 1j * x[1]
        w = 1 - 1 / z**2
        for zk, G in ((X1 + 1j * Y1, GAM), (X1 - 1j * Y1, -GAM)):
            dz = z - zk
            w += -1j * G / (2 * jnp.pi) * jnp.conj(dz) / (jnp.abs(dz)**2 + DEL**2)        # regularized vortex
            w += 1j * G / (2 * jnp.pi) / (z - 1 / jnp.conj(zk))                            # image (inside cylinder)
        return jnp.array([w.real, -w.imag])
    @staticmethod
    def psi(x):
        r2 = x @ x; out = x[1] - x[1] / r2
        for (xk, yk, G) in ((X1, Y1, GAM), (X1, -Y1, -GAM)):
            d2 = (x[0] - xk)**2 + (x[1] - yk)**2
            rk2 = xk**2 + yk**2; xi, yi = xk / rk2, yk / rk2                       # image at 1/conj(z_k)
            out += -G / (4 * jnp.pi) * jnp.log(d2 + DEL**2) + G / (4 * jnp.pi) * jnp.log((x[0] - xi)**2 + (x[1] - yi)**2)
        return out
    def bump(self, x, c=MID):
        return jnp.exp(-jnp.sum((x - c)**2) / (2 * 0.3**2))
    def chiA(self, x):
        # camera A watches both separation points, camera B both attached eddies; chi_A = soft nearest-camera partition
        dA = jnp.minimum(jnp.sum((x - CAM_A)**2), jnp.sum((x - CAM_A * FLIP)**2))
        dB = jnp.minimum(jnp.sum((x - CAM_B)**2), jnp.sum((x - CAM_B * FLIP)**2))
        return jax.nn.sigmoid((dB - dA) / 0.35)
    def dU(self, x):          # U_B - U_A : the two views disagree on the cross-stream velocity in the shear layers
        return jnp.array([0.0, self.b * self.bump(x) - self.blo * self.bump(x, MID * FLIP)])
    def drift_c(self, x, t=0.0):
        cA = self.chiA(x)
        return self.U(x) + (0.5 - cA) * self.dU(x)       # chi_A (U - dU/2) + chi_B (U + dU/2)
    def drift(self, x, t=0.0):
        # Heun-effective drift: the discrete reference kernel stays Gaussian (exact weights) but rotation inside
        # the eddies is integrated to O(dt^3) instead of spiralling outward as explicit Euler does
        dt = self.T / self.N; b1 = self.drift_c(x, t)
        return 0.5 * (b1 + self.drift_c(x + b1 * dt, t))
    def sigval(self, x):
        u = self.U(x); return self.s * (self.sig0 + self.alpha * jnp.sqrt(u @ u + 1e-12))
    def fblock(self, x):      # kinematic blocking: wall-normal fluctuations vanish at the impermeable wall
        r = jnp.sqrt(x @ x); return jnp.sqrt(((r - 1.0)**2 + 1e-4) / ((r - 1.0)**2 + self.ell**2))   # floor 0.01/ell at r=1
    def sigma(self, x):
        r = jnp.sqrt(x @ x); n = x / r; t = jnp.array([-n[1], n[0]])
        return self.sigval(x) * (self.fblock(x) * jnp.outer(n, n) + jnp.outer(t, t))
    def V(self, x, t=0.0):
        cA = self.chiA(x); du = self.dU(x); S = self.sigma(x); y = jnp.linalg.solve(S, du)
        return cA * (1 - cA) * (y @ y) / 2
    def _lg(self, c):
        c = jnp.asarray(c); rt = self.rt
        return lambda x: -jnp.sum((x - c)**2) / (2 * rt**2)
    def _lgpsi(self, sgn):
        # trapped deep in the upper (sgn=+1) / lower (sgn=-1) eddy: sgn*psi < -q*PSIC, on the correct side of the axis
        q, w = self.q * PSIC, self.w * PSIC
        return lambda x: -0.5 * (jax.nn.relu(sgn * self.psi(x) + q) / w)**2 - 0.5 * (jax.nn.relu(-sgn * x[1]) / (w / PSIC * 0.5))**2
    def barrier(self, x):     # keeps instantons outside the cylinder (not part of the target)
        r = jnp.sqrt(x @ x); return 400.0 * jax.nn.relu(1.02 - r)**2
    def post(self, x):        # slip wall: reflect radially at r = 1
        r = jnp.sqrt(x @ x); return jnp.where(r < 1.0, x * (2.0 - r) / r, x)

PSIC = float(-Flow.psi(jnp.array(VUP)))     # |psi| at the upper eddy core (psi < 0 inside the upper eddy)

def sep_point():
    m = Flow(); th = np.linspace(1e-3, np.pi - 1e-3, 4000); pts = np.stack([np.cos(th), np.sin(th)], 1)
    U = np.array(jax.vmap(m.U)(jnp.asarray(pts))); ut = -U[:, 0] * np.sin(th) + U[:, 1] * np.cos(th)
    xs = np.linspace(1.01, 8, 3000); u = np.array(jax.vmap(m.U)(jnp.stack([jnp.asarray(xs), 0 * jnp.asarray(xs)], 1)))[:, 0]
    return np.degrees(th[np.where(np.diff(np.sign(ut)))[0]]), xs[np.where(np.diff(np.sign(u)))[0]], u.min()

# ------------------------------------------------------------------ polar-grid oracle
RMAX = 7.0
def set_grid(nphi):
    global NPHI, DPHI, NRHO, RHO, DRHO, PHI
    NPHI = nphi; DPHI = 2 * np.pi / NPHI
    NRHO = int(round(np.log(RMAX) / DPHI)) + 1
    RHO = np.linspace(0, np.log(RMAX), NRHO); DRHO = RHO[1] - RHO[0]
    PHI = np.arange(NPHI) * DPHI
set_grid(320)

def oracle(model, gfun_list, nt=1600, store=8):
    """Solve d_t h + bbar.grad h + kappa Lap h - V h = 0 in polar coordinates (rho = log r), Neumann at r=1,
    h=0 at r=RMAX, periodic in phi; hybrid central/upwind differences; Crank-Nicolson with a fixed LU."""
    R, P = np.meshgrid(np.exp(RHO), PHI, indexing="ij")
    X = np.stack([R * np.cos(P), R * np.sin(P)], -1).reshape(-1, 2)
    fb = jax.jit(jax.vmap(model.drift_c)); fs = jax.jit(jax.vmap(model.sigval)); fV = jax.jit(jax.vmap(model.V))
    B = np.asarray(fb(jnp.asarray(X))).reshape(NRHO, NPHI, 2)
    kap = 0.5 * np.asarray(fs(jnp.asarray(X))).reshape(NRHO, NPHI)**2              # tangential: A_t / 2
    fbk = np.asarray(jax.vmap(model.fblock)(jnp.asarray(X))).reshape(NRHO, NPHI)
    kapn = kap * fbk**2                                                                # wall-normal: A_n / 2
    Vv = np.asarray(fV(jnp.asarray(X))).reshape(NRHO, NPHI)
    br = B[..., 0] * np.cos(P) + B[..., 1] * np.sin(P); bp = -B[..., 0] * np.sin(P) + B[..., 1] * np.cos(P)
    # generator (1/r^2)[ r b_r d_rho + r b_phi d_phi + kn (d_rho^2 - d_rho) + kt d_rho + kt d_phi^2 ]
    cr = br / R + (kap - kapn) / R**2; cp = bp / R; dd = kap / R**2; ddn = kapn / R**2
    n = NRHO * NPHI; idx = lambda i, j: i * NPHI + (j % NPHI)
    rows, cols, vals = [], [], []
    def add(i, j, ii, jj, v):
        if ii < 0: ii = 1                                  # Neumann ghost at r = 1
        if ii >= NRHO: return                              # Dirichlet zero outside
        rows.append(idx(i, j)); cols.append(idx(ii, jj)); vals.append(v)
    for i in range(NRHO):
        for j in range(NPHI):
            d = dd[i, j]; dn = ddn[i, j]
            # diffusion (anisotropic, diagonal in polar coordinates)
            add(i, j, i, j, -2 * d / DPHI**2 - 2 * dn / DRHO**2 - Vv[i, j])
            for (ii, jj) in ((i, j + 1), (i, j - 1)): add(i, j, ii, jj, d / DPHI**2)
            for (ii, jj) in ((i + 1, j), (i - 1, j)): add(i, j, ii, jj, dn / DRHO**2)
            # advection, rho direction (zero at the wall)
            c = cr[i, j] if i > 0 else 0.0
            if abs(c) * DRHO / max(dn, 1e-14) <= 2:
                add(i, j, i + 1, j, c / (2 * DRHO)); add(i, j, i - 1, j, -c / (2 * DRHO))
            elif c > 0: add(i, j, i + 1, j, c / DRHO); add(i, j, i, j, -c / DRHO)
            else: add(i, j, i, j, c / DRHO); add(i, j, i - 1, j, -c / DRHO)
            c = cp[i, j]
            if abs(c) * DPHI / max(d, 1e-14) <= 2:
                add(i, j, i, j + 1, c / (2 * DPHI)); add(i, j, i, j - 1, -c / (2 * DPHI))
            elif c > 0: add(i, j, i, j + 1, c / DPHI); add(i, j, i, j, -c / DPHI)
            else: add(i, j, i, j, c / DPHI); add(i, j, i, j - 1, -c / DPHI)
    A = csr_matrix((vals, (rows, cols)), shape=(n, n))
    dt = model.T / nt
    lu = splu((identity(n) - 0.5 * dt * A).tocsc()); Bm = (identity(n) + 0.5 * dt * A).tocsr()
    luBE = lu    # (I - dt/2 A)^{-1}: a backward-Euler half step
    out = []
    for gfun in gfun_list:
        h = np.asarray(jax.vmap(gfun)(jnp.asarray(X))).ravel(); h = np.exp(h)
        lev = [h.reshape(NRHO, NPHI).copy()]
        for k in range(nt):
            if k < 4:     # Rannacher start: two backward-Euler half steps per step damp CN oscillations
                h = luBE.solve(h); h = luBE.solve(h)
            else:
                h = lu.solve(Bm @ h)
            if (k + 1) % store == 0: lev.append(h.reshape(NRHO, NPHI).copy())
        out.append(np.array(lev[::-1]))
    return out, dict(kap=kap, V=Vv, B=B)

def interp_polar(F, x):
    """Bilinear interpolation of a polar-grid field at Cartesian points (numpy)."""
    from scipy.ndimage import map_coordinates
    r = np.sqrt((x**2).sum(-1)); ph = np.mod(np.arctan2(x[..., 1], x[..., 0]), 2 * np.pi)
    Fp = np.concatenate([F, F[:, :1]], 1)
    return map_coordinates(Fp, [np.log(np.maximum(r, 1.0)) / DRHO, ph / DPHI], order=1, mode="nearest")

def doob_guide(hs, N):
    """Exact (grid) Doob guide: grad log of the summed oracle h, interpolated in space (bilinear) and time (nearest level)."""
    from jax.scipy.ndimage import map_coordinates as mc
    H = sum(hs); L = H.shape[0]
    LH = jnp.asarray(np.log(np.maximum(np.concatenate([H, H[:, :, :1]], 2), 1e-300)))
    drho, dphi = DRHO, DPHI
    def logh(x, n):
        k = jnp.clip(jnp.round(n * (L - 1) / N).astype(int), 0, L - 1)
        r = jnp.sqrt(x @ x); ph = jnp.mod(jnp.arctan2(x[1], x[0]), 2 * jnp.pi)
        return mc(LH[k], [jnp.atleast_1d(jnp.log(jnp.maximum(r, 1.0)) / drho), jnp.atleast_1d(ph / dphi)], order=1, mode="nearest")[0]
    return jax.grad(logh)


class PolarFlow:
    """The same tracer SDE written in the cylinder's natural coordinates y = (rho, theta) = (log r, unwrapped angle),
    obtained by Ito's formula from the Cartesian model.  Instantons, Riccati tubes and exact weights are then computed
    in y: a Gaussian in (rho, theta) is a banana in the plane that follows the wall.  Targets and penalties are
    evaluated through x(y), so they are automatically 2*pi-periodic in theta."""
    def __init__(self, flow):
        self.f = flow; self.T, self.N, self.d, self.m = flow.T, flow.N, 2, 2
        x0 = np.asarray(flow.x0); self.x0 = jnp.array([np.log(np.hypot(*x0)), np.arctan2(x0[1], x0[0]) % (2 * np.pi)])
        self.logg_list = [(lambda lg: (lambda y: lg(self.X(y))))(lg) for lg in flow.logg_list]
    @staticmethod
    def X(y): return jnp.exp(y[0]) * jnp.array([jnp.cos(y[1]), jnp.sin(y[1])])
    @staticmethod
    def Phi(x): return jnp.array([0.5 * jnp.log(x @ x), jnp.arctan2(x[1], x[0])])
    def drift_c(self, y, t=0.0):
        x = self.X(y); D = jax.jacfwd(self.Phi)(x); Hs = jax.hessian(self.Phi)(x)
        S = self.f.sigma(x); a = S @ S.T
        return D @ self.f.drift_c(x, t) + 0.5 * jnp.einsum("ij,kij->k", a, Hs)
    def drift(self, y, t=0.0):
        dt = self.T / self.N; b1 = self.drift_c(y, t)
        return 0.5 * (b1 + self.drift_c(y + b1 * dt, t))
    def sigma(self, y):
        x = self.X(y); return jax.jacfwd(self.Phi)(x) @ self.f.sigma(x)
    def V(self, y, t=0.0): return self.f.V(self.X(y), t)
    def barrier(self, y): return 400.0 * jax.nn.relu(0.02 - y[0])**2
    def post(self, y): return jnp.array([jnp.abs(y[0]), y[1]])           # slip wall: reflect at rho = 0
