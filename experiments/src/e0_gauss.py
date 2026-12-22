"""E0 (rung zero): two Gaussian endpoint experts on Brownian motion. Every quantity is closed form.
R: dX = sqrt(eps) dW, X_0 = 0 on [0,T]. Expert k prefers X_T near m_k = (-mu, +mu): L_k = exp(-(x-m_k)^2/2s0^2).
"""
import numpy as np, time
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from common import *

eps, T, s0, A0 = 1.0, 1.0, 0.3, 2.5     # fused target centred at A0, experts at A0 -/+ mu
NS = 400
_u = (s0**2 + eps*T) * (s0**2 / (s0**2 + eps*T))**(np.arange(NS + 1) / NS)   # u = s0^2 + eps*tau, geometric
TGRID = T - (_u - s0**2) / eps; TGRID[0], TGRID[-1] = 0.0, T

def hk(tau, x, m):            # expert backward function (reference Doob function of L_k)
    v = s0**2 + eps * tau
    return np.sqrt(s0**2 / v) * np.exp(-(x - m)**2 / (2 * v))
def bk(tau, x, m):            # cached expert drift  b_k = eps d_x log h_k
    return -eps * (x - m) / (s0**2 + eps * tau)
def H(tau, x, mu):            # reference backward function of L1 L2 (combined tilt)
    w = s0**2 / 2
    return np.exp(-mu**2 / s0**2) * np.sqrt(w / (w + eps * tau)) * np.exp(-(x - A0)**2 / (2 * (w + eps * tau)))
def logEL(m):                 # log E_R L_k
    v = eps * T; return 0.5 * np.log(s0**2 / (s0**2 + v)) - m**2 / (2 * (s0**2 + v))
def Zexact(mu):
    return H(T, 0.0, mu) / np.exp(logEL(A0 - mu) + logEL(A0 + mu))
def logPsi_exact(x, mu):
    return -((x - A0 + mu)**2 + (x - A0 - mu)**2) / (2 * s0**2) - logEL(A0 - mu) - logEL(A0 + mu)

def simulate(mu, N, mode, rng):
    """Return log of dP*/dQ (unnormalized, i.e. log Psi + log dR/dQ) for paths X~Q.
    mode: 'R' reference, 'P1' expert 1, 'nominal' Q_bbar, 'doob' exact composed process."""
    x = np.zeros(N); logw = np.zeros(N); fk = np.zeros(N)
    logl1 = np.zeros(N); logl2 = np.zeros(N); logq = np.zeros(N)   # Girsanov exponents wrt R
    for n in range(NS):
        dt = TGRID[n + 1] - TGRID[n]; tau = T - TGRID[n]
        b1, b2 = bk(tau, x, A0 - mu), bk(tau, x, A0 + mu)
        bbar = b1 + b2
        if mode == "R": b = 0 * x
        elif mode == "P1": b = b1
        elif mode == "nominal": b = bbar
        elif mode == "cum1":      # nominal + gradient of the first-cumulant (Jensen) approximation of log h
            u = s0**2 + eps * tau
            b = bbar + 2 * eps * (x - A0) * (u**3 - s0**6) / (3 * u**4)
        else: b = -2 * eps * (x - A0) / (s0**2 + 2 * eps * tau)
        dW = rng.standard_normal(N) * np.sqrt(dt)
        dX = b * dt + np.sqrt(eps) * dW
        # Euler-kernel log-likelihood ratios vs R for each drift, evaluated on the realized increment
        for arr, bb in ((logl1, b1), (logl2, b2), (logq, b)):
            arr += (bb * dX - 0.5 * bb**2 * dt) / eps
        fk += (b1 * b2 / eps) * dt           # -int V dt with V = -theta1.theta2
        x = x + dX
    # normalize expert likelihoods: dP_k/dR = L_k / E_R L_k ;  the Euler exponents equal this up to O(dt)
    # exact continuous-time Psi = (dP1/dR)(dP2/dR) = L1 L2/(E L1 E L2); proposal density by exact Euler-kernel ratio
    return logPsi_exact(x, mu) - logq, x, dict(l1=logl1, l2=logl2, fk=fk, q=logq, fkw=logq + fk - logq)

def main():
    rng = np.random.default_rng(1)
    out = {}
    # ---------- (1) discrete-time exactness of the factorization (Euler kernels, common covariance)
    mu = 1.0
    _, xT, d = simulate(mu, 2000, "nominal", rng)
    gap = np.max(np.abs((d["l1"] + d["l2"]) - (d["q"] + d["fk"])))
    out["discrete_factorization_maxgap"] = gap
    # ---------- (2) estimators of Z versus separation mu
    mus = np.linspace(0, 1.5, 7); N = 20000
    rows = []
    for mu in mus:
        r = dict(mu=mu, Z=Zexact(mu))
        for mode in ("R", "P1", "nominal", "cum1", "doob"):
            lw, xT, _ = simulate(mu, N, mode, rng)
            st = weight_stats(lw); st["rel_bias"] = np.exp(st["logZ"]) / Zexact(mu) - 1
            r[mode] = st
        rows.append(r)
        print(f"mu={mu:.2f} Z={Zexact(mu):.3e} " + " ".join(f"{m}:cv2={r[m]['cv2']:.2e},bias={r[m]['rel_bias']:+.3f}" for m in ("R","P1","nominal","cum1","doob")))
    out["estimators"] = rows
    # ---------- (3) endpoint laws at mu = 1: nominal (unweighted / weighted) vs exact
    mu = 1.0
    lw, xT, _ = simulate(mu, 200000, "nominal", rng)
    w = np.exp(lw - lw.max()); w /= w.sum()
    var_star = 1 / (2 / s0**2 + 1 / (eps * T)); mean_star = A0 * var_star * 2 / s0**2
    mw = np.sum(w * xT)
    out["endpoint"] = dict(mean_star=mean_star, var_star=var_star, mean_nominal=xT.mean(), var_nominal=xT.var(),
                           mean_weighted=mw, var_weighted=np.sum(w * (xT - mw)**2),
                           ess=1 / np.sum(w**2) / len(w))
    # ---------- (4) PDE check of the interaction factorization h = H/(h1 h2)
    xg = np.linspace(A0 - 4, A0 + 4, 801); M = len(xg); dx = xg[1] - xg[0]
    nt = 4000; dtp = T / nt
    D2 = diags([1, -2, 1], [-1, 0, 1], shape=(M, M)) / dx**2
    D1 = diags([-1, 0, 1], [-1, 0, 1], shape=(M, M)) / (2 * dx)
    h = np.ones(M)        # terminal condition g = 1 (no query)
    errs = []
    for n in range(nt):   # march backward in tau, Crank-Nicolson, coefficients at mid-step
        tau = (n + 0.5) * dtp
        b1, b2 = bk(tau, xg, A0 - mu), bk(tau, xg, A0 + mu)
        A = (diags(b1 + b2) @ D1 + 0.5 * eps * D2 + diags(b1 * b2 / eps)).tolil()
        A[0, :] = 0; A[-1, :] = 0; A = A.tocsc()
        h = splu((diags(np.ones(M)) - 0.5 * dtp * A).tocsc()).solve(h + 0.5 * dtp * (A @ h))
        tau1 = (n + 1) * dtp
        exact = H(tau1, xg, mu) / (hk(tau1, xg, A0 - mu) * hk(tau1, xg, A0 + mu))
        h[0], h[-1] = exact[0], exact[-1]
        if (n + 1) % 200 == 0:
            core = np.abs(xg - A0) < 2.5
            errs.append((tau1, np.max(np.abs(h[core] / exact[core] - 1))))
    out["pde_check"] = errs
    out["pde_Z"] = dict(numeric=float(np.interp(0, xg, h)), exact=Zexact(mu))
    print("PDE rel err:", errs[-1], out["pde_Z"])
    # ---------- (5) log Z_beta over the beta plane (closed form, general beta)
    v = eps * T
    def logZb(b1, b2, mu=1.0):
        m1, m2 = A0 - mu, A0 + mu
        a = (b1 + b2) / (2 * s0**2); bb = (b1 * m1 + b2 * m2) / s0**2; c = (b1 * m1**2 + b2 * m2**2) / (2 * s0**2)
        lE = -0.5 * np.log(1 + 2 * a * v) + bb**2 * v / (2 * (1 + 2 * a * v)) - c
        return lE - b1 * logEL(m1) - b2 * logEL(m2)
    bg = np.linspace(0, 2, 201); B1, B2 = np.meshgrid(bg, bg)
    out["logZ_corner"] = dict(fusion=logZb(1, 1), consensus=logZb(.5, .5), check=np.log(Zexact(1.0)))
    # ---------- (6) early-steering floor F(t): reference prefix (quadrature) and nominal prefix (MC)
    ts = np.linspace(0, T, 41)[:-1]
    gx, gw = np.polynomial.hermite_e.hermegauss(160); gw = gw / gw.sum()
    Zv = Zexact(mu); H0 = H(T, 0.0, mu)
    FR = np.array([np.sum(gw * H(T - t, np.sqrt(eps * t) * gx, mu)**2) / H0**2 - 1 for t in ts])
    Nf = 400000; x = np.zeros(Nf); cum = np.zeros(Nf); Fnom = []
    tf = np.linspace(0, T, 2001); 
    for n in range(2000):
        t, dt = tf[n], tf[n + 1] - tf[n]; tau = T - t
        if n % 100 == 0:
            hh = H(tau, x, mu) / (hk(tau, x, A0 - mu) * hk(tau, x, A0 + mu))
            Fnom.append((t, np.mean((np.exp(cum) * hh)**2) / Zv**2 - 1))
        b1, b2 = bk(tau, x, A0 - mu), bk(tau, x, A0 + mu)
        cum += (b1 * b2 / eps) * dt
        x = x + (b1 + b2) * dt + np.sqrt(eps * dt) * rng.standard_normal(Nf)
    # KL lower bounds 1/2 E_P* int |theta*|^2, theta* relative to each prefix dynamics, along exact Doob paths
    x = np.zeros(Nf); aR = aN = 0.0
    for n in range(NS):
        dt = TGRID[n + 1] - TGRID[n]; tau = T - TGRID[n]
        bstar = -2 * eps * (x - A0) / (s0**2 + 2 * eps * tau); bbar = bk(tau, x, A0 - mu) + bk(tau, x, A0 + mu)
        aR += 0.5 * np.mean(bstar**2) / eps * dt; aN += 0.5 * np.mean((bstar - bbar)**2) / eps * dt
        x = x + bstar * dt + np.sqrt(eps * dt) * rng.standard_normal(Nf)
    out["floor"] = dict(t=ts, FR=FR, nominal=Fnom, klR_T=aR, klN_T=aN)
    var_star = 1 / (2 / s0**2 + 1 / (eps * T)); mean_star = A0 * var_star * 2 / s0**2
    dump("e0", out)

    # ================= figure
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.4)); fig.subplots_adjust(hspace=0.85, wspace=0.55)
    ax = axs[0, 0]; xs = A0 + np.linspace(-1.6, 1.6, 300)
    for j, tau in enumerate((1.0, 0.3, 0.05)):
        ax.plot(xs, bk(tau, xs, A0 - 1) + bk(tau, xs, A0 + 1), color=C[j], ls="--", lw=1.2)
        ax.plot(xs, -2 * eps * (xs - A0) / (s0**2 + 2 * eps * tau), color=C[j], lw=1.6, label=fr"$\tau={tau:g}$")
    ax.set_xlabel("$x$"); ax.set_ylabel("drift"); ax.set_title(r"drifts: $\bar b$ (dashed), $b^\star$")
    ax.legend(loc="upper right"); ax.set_ylim(-12, 12); panel_label(ax, "a")
    ax = axs[0, 1]
    lw, xT, _ = simulate(1.0, 100000, "nominal", rng); w = np.exp(lw - lw.max())
    bins = np.linspace(mean_star - 0.9, mean_star + 0.9, 37)
    ax.hist(xT, bins, density=True, color=C[3], alpha=0.55, label="nominal, unweighted")
    ax.hist(xT, bins, weights=w, density=True, histtype="step", color=C[0], lw=1.6, label="nominal, reweighted")
    ax.plot(bins, np.exp(-(bins - mean_star)**2 / (2 * var_star)) / np.sqrt(2 * np.pi * var_star), color=INK, lw=1, ls=":", label=r"exact $\mathsf{P}^\star$")
    ax.set_xlabel("$X_T$"); ax.set_ylabel("density"); ax.set_title(r"endpoint law, $\mu=1$"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.2)
    panel_label(ax, "b")
    ax = axs[0, 2]
    lab = {"R": "reference $\\mathsf{R}$", "P1": "one expert $\\mathsf{P}_1$", "nominal": r"nominal $\mathsf{Q}_{\bar b}$", "cum1": "nominal + 1st cumulant", "doob": "exact Doob"}
    for j, m in enumerate(("R", "P1", "nominal", "cum1", "doob")):
        ax.semilogy(mus, [max(r[m]["cv2"], 1e-6) for r in rows], "o-", color=C[j], ms=3.5, label=lab[m])
    ax.set_xlabel(r"separation $\mu$"); ax.set_ylabel(r"$\mathrm{CV}^2$ of weights"); ax.set_title("proposal quality")
    ax.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2); panel_label(ax, "c")
    ax = axs[1, 0]
    tt = [e[0] for e in errs]; ee = [e[1] for e in errs]
    ax.semilogy(tt, ee, "o-", color=C[0], ms=3.5)
    ax.set_xlabel(r"time-to-go $\tau$"); ax.set_ylabel("max rel. error"); ax.set_title(r"PDE $h$ vs $H/(h_1h_2)$")
    panel_label(ax, "d")
    ax = axs[1, 1]
    LZ = logZb(B1, B2)
    cs = ax.contourf(B1, B2, LZ, levels=np.linspace(-25, 2, 28), cmap="Blues_r")
    ax.contour(B1, B2, LZ, levels=[0], colors=INK, linewidths=1.0)
    ax.plot([0, 1], [1, 0], color=C[1], lw=1.4); ax.plot([1], [1], "o", color=C[1], ms=4)
    ax.text(0.22, 0.86, "simplex", color=C[1], fontsize=7, rotation=-45); ax.text(1.05, 1.07, "fusion", color=INK, fontsize=7)
    ax.set_xlabel(r"$\beta_1$"); ax.set_ylabel(r"$\beta_2$"); ax.set_title(r"$\log Z_{\boldsymbol{\beta}}$, $\mu=1$")
    ax.grid(False); fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03); panel_label(ax, "e")
    ax = axs[1, 2]
    ax.plot(ts, np.log1p(FR), color=C[0], label=r"prefix $\mathsf{R}$")
    ax.plot([f[0] for f in Fnom], np.log1p([f[1] for f in Fnom]), color=C[1], label=r"prefix $\mathsf{Q}_{\bar b}$")
    ax.axhline(aR, color=C[0], ls=":", lw=1); ax.axhline(aN, color=C[1], ls=":", lw=1)
    ax.set_xlabel("steering onset $t$"); ax.set_ylabel(r"$\log(1+F(t))$"); ax.set_title("delayed-steering floor")
    ax.text(0.03, aR + 0.12, "relative-entropy bounds (dotted)", fontsize=6.5, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2); panel_label(ax, "f")
    save(fig, "e0_gauss")
    print("done", out["discrete_factorization_maxgap"], out["endpoint"], out["logZ_corner"], aR, aN)

if __name__ == "__main__":
    t0 = time.time(); main(); print("elapsed", time.time() - t0)
