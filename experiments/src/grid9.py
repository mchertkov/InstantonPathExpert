"""E1 (revised): IEEE/WSCC 9-bus system, structure-preserving swing model, after an AI-training power burst at a
data-centre bus.  Classical machines behind x'_d + GSU reactance; lossless network; frequency-dependent loads give
first-order bus-angle dynamics (Bergen-Hill).  Preset governor droop in the reference.  Two emergency experts:
 (1) DC-droop retune at the co-located generator G2,  (2) GSU-transformer flow limiter at G2 and G3.
Query: the short-time overload element of the G2 OR the G3 step-up transformer (an I^2 t integral of the loading
above rating, carried as two extra noiseless states) reaches its trip level by time T."""
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import fsolve
jax.config.update("jax_enable_x64", True)

WS = 2 * np.pi * 60
H = np.array([23.64, 6.40, 3.01]); MM = 2 * H / WS                      # inertia, p.u. s^2/rad (100 MVA base)
SR = np.array([247.5, 192.0, 128.0]); KD = SR / 100 / (0.05 * WS)        # preset droop R = 5 %, p.u./(rad/s)
DG = 0.2 * KD                                                             # mechanical damping
XD = np.array([0.0608, 0.1198, 0.1813]); XT = np.array([0.0576, 0.0625, 0.0586])
GEN_BUS = [4, 7, 9]                                                       # high-voltage buses of G1..G3
LINES = [(4, 5, 0.085), (4, 6, 0.092), (5, 7, 0.161), (6, 9, 0.170), (7, 8, 0.072), (8, 9, 0.1008)]
WEAK = 1.0                                                                # reactance scaling (1 = standard data)
E = 1.05
BUSES = [4, 5, 6, 7, 8, 9]; IB = {b: k for k, b in enumerate(BUSES)}
DL = np.full(6, 0.1)                                                      # load-frequency damping per bus
PL0 = {5: 1.25, 6: 0.90, 8: 1.00}                                        # base loads; bus 8 hosts the data centre
PG = np.array([np.nan, 1.55, 1.05])                                       # dispatch (G1 is the slack)

BG = 1 / (WEAK * (XD + XT))
BL = np.zeros((6, 6))
for i, j, x in LINES: BL[IB[i], IB[j]] = BL[IB[j], IB[i]] = 1 / (WEAK * x)

def pl_vec(extra8=0.0):
    p = np.zeros(6)
    for b, v in PL0.items(): p[IB[b]] = v
    p[IB[8]] += extra8; return p

def equilibrium(scale=1.0):
    """Lossless power flow with G2, G3 dispatched and G1 slack; returns delta (3), theta (6), Pm (3)."""
    pl = pl_vec() * scale; pg23 = PG[1:] * scale
    def res(z):
        d = z[:3]; th = z[3:]
        r = []
        pe = E * BG * np.sin(d - th[[IB[b] for b in GEN_BUS]])
        r += list(pe[1:] - pg23)
        for k in range(6):
            inj = sum(E * BG[i] * np.sin(d[i] - th[k]) for i in range(3) if IB[GEN_BUS[i]] == k)
            r.append(inj - pl[k] - sum(BL[k, l] * np.sin(th[k] - th[l]) for l in range(6)))
        return r + [th[0]]           # reference angle: bus 4
    z = fsolve(res, np.zeros(9)); d, th = z[:3], z[3:]
    pm = E * BG * np.sin(d - th[[IB[b] for b in GEN_BUS]])
    return d, th, pm

class Grid9:
    """State x = (delta_1..3, omega_1..3, theta_4..9).  Noise channels: the three swing equations (mechanical power)
    and the three load buses 5, 6, 8 (the data centre has the largest fluctuations)."""
    def __init__(self, dP=1.5, s=1.0, sg=0.03, sl=(0.14, 0.14, 1.1), dk=0.0, kf=0.0, beta=(1.0, 1.0),
                 T=2.0, N=1000, wtgt=0.05, flim=0.95, wf=0.1, scale=1.0, which=(1, 2), tau=0.15, wh=0.05, tc=0.25):
        self.d0, self.th0, self.pm = equilibrium(scale)
        pl = pl_vec() * scale; pl[IB[8]] += dP; self.pl = jnp.asarray(pl)           # AI-training burst at bus 8
        # load fluctuations are Ornstein-Uhlenbeck (correlation time tc) rather than white: three extra states
        self.T, self.N, self.d, self.m = T, N, 17, 6
        self.tc = tc
        self.x0 = jnp.asarray(np.concatenate([self.d0, np.zeros(3), self.th0, np.zeros(2), np.zeros(3)]))
        self.rate = jnp.asarray(SR / 100); self.tau, self.wh = tau, wh
        self.s = s; self.sg, self.sl = sg * s, np.asarray(sl) * s
        self.dk, self.kf, self.beta = dk, kf, beta
        self.wtgt = wtgt
        self.flim = flim * SR / 100; self.wf = wf                               # limiter acts above 95 % of rating
        S = np.zeros((17, 6))
        for i in range(3): S[3 + i, i] = self.sg / MM[i]
        for k in range(3): S[14 + k, 3 + k] = self.sl[k]                       # OU drivers of the three loads
        self.S = jnp.asarray(S); self.Spinv = jnp.asarray(np.linalg.pinv(S))
        self.which = which
        self.logg_list = [self._lg(i) for i in which]
    # ---------------------------------------------------------------- physics
    def gsu_angle(self, x):
        return x[:3] - x[6:12][jnp.array([IB[b] for b in GEN_BUS])]
    def gsu_flow(self, x):
        return E * jnp.asarray(BG) * jnp.sin(self.gsu_angle(x))
    def b0(self, x, t=0.0):
        d, w, th = x[:3], x[3:6], x[6:12]; y = x[14:17]
        pe = self.gsu_flow(x)
        dw = (jnp.asarray(self.pm) - jnp.asarray(KD + DG) * w - pe) / jnp.asarray(MM)
        inj = jnp.zeros(6).at[jnp.array([IB[b] for b in GEN_BUS])].add(pe)
        flows = jnp.sum(jnp.asarray(BL) * jnp.sin(th[:, None] - th[None, :]), 1)
        yl = jnp.zeros(6).at[jnp.array([IB[5], IB[6], IB[8]])].set(y)
        dth = (inj - self.pl - yl - flows) / jnp.asarray(DL)
        load = (pe[1:] / self.rate[1:])**2 - 1.0                                # relay heating above rating
        dh = self.wh * jax.nn.softplus(load / self.wh) / self.tau
        return jnp.concatenate([w, dw, dth, dh, -y / self.tc])
    def u1(self, x):   # expert 1: extra droop dk at the co-located G2 (acts on omega_2)
        return jnp.zeros(17).at[4].set(-self.dk * x[4] / MM[1])
    def CF(self, x):   # soft-wall stress of the GSU flows of G2 and G3
        f = self.gsu_flow(x)[1:]; return jnp.sum(self.wf * jax.nn.softplus((f - jnp.asarray(self.flim[1:])) / self.wf))
    def u2(self, x):   # expert 2: GSU flow limiter at G2, G3 -- gradient of the stress w.r.t. the rotor angles
        g = jax.grad(self.CF)(x)[1:3]
        return jnp.zeros(17).at[4:6].set(-self.kf * g / jnp.asarray(MM[1:]))
    def theta(self, u):  # u lies in the range of S: theta = S^+ u
        return self.Spinv @ u
    def drift_c(self, x, t=0.0):
        b1, b2 = self.beta
        return self.b0(x, t) + b1 * self.u1(x) + b2 * self.u2(x)
    def drift(self, x, t=0.0):
        dt = self.T / self.N; k1 = self.drift_c(x, t)
        return 0.5 * (k1 + self.drift_c(x + k1 * dt, t))
    def sigma(self, x): return self.S
    def V(self, x, t=0.0):
        b1, b2 = self.beta; t1 = self.theta(self.u1(x)); t2 = self.theta(self.u2(x)); tb = b1 * t1 + b2 * t2
        return 0.5 * (b1 * t1 @ t1 + b2 * t2 @ t2 - tb @ tb)
    def _lg(self, i):      # i = 1 (G2) or 2 (G3): relay heat at T beyond the trip level 1
        return lambda x: -0.5 * (jax.nn.relu(1.0 - x[12 + i - 1]) / self.wtgt)**2
