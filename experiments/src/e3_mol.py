"""E3: ligand unbinding coupled to a receptor conformational switch (overdamped, k_BT = 1).
Ligand expert: Doob drift for 'unbound at T' in the ligand-only model G(s).
Receptor expert: Doob drift for 'inactive at T' in the receptor-only model U_q(q).
Reference: the coupled model with G + U_q + W(s,q). The experts act on orthogonal noise directions (no FK
correction between them); the price of training them on the uncoupled models is the explicit mismatch weight
exp(-1/2 int (u1 dW/ds + u2 dW/dq) dt). Oracle: 2D backward equation on a grid."""
import numpy as np, time
from scipy.sparse import diags, kron, identity
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates
from common import *

DS_, DQ_ = 1.0, 1.0
EB, EH, SB, SH, SBAR = 5.0, 2.0, 0.2, 0.15, 0.7
U0, DELTA, MU = 3.0, 1.0, 3.0
T = 3.0; X0 = np.array([0.0, 1.0])
SLO, SHI, QLO, QHI = -0.8, 3.0, -2.0, 2.0

def B(s): return np.exp(-s**2 / (2 * SB**2))
def Bb(s): return np.exp(-(s - SBAR)**2 / (2 * SH**2))
def G(s): return -EB * B(s) + EH * Bb(s)
def dG(s): return EB * s / SB**2 * B(s) - EH * (s - SBAR) / SH**2 * Bb(s)
def Uq(q): return U0 * (q**2 - 1)**2 + 0.5 * DELTA * q
def dUq(q): return 4 * U0 * q * (q**2 - 1) + 0.5 * DELTA
def W(s, q, lam): return -MU * B(s) * (1 + q) / 2 + lam * Bb(s) * (1 - q) / 2
def dWs(s, q, lam): return -MU * (-s / SB**2) * B(s) * (1 + q) / 2 + lam * (-(s - SBAR) / SH**2) * Bb(s) * (1 - q) / 2
def dWq(s, q, lam): return -MU * B(s) / 2 - lam * Bb(s) / 2
def g1(s): return 1 / (1 + np.exp(-(s - 1.4) / 0.1))      # unbound
def g2(q): return 1 / (1 + np.exp((q + 0.3) / 0.1))       # inactive

H_ = 0.02; SG = np.arange(SLO, SHI + 1e-9, H_); QG = np.arange(QLO, QHI + 1e-9, H_)
NT = 1500; DTP = T / NT; STORE = 5

def d1d2(n, h):
    e = np.ones(n)
    D1 = diags([-e[:-1], e[:-1]], [-1, 1], shape=(n, n)).tolil() / (2 * h)
    D2 = diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], shape=(n, n)).tolil() / h**2
    D1[0, :] = 0; D1[-1, :] = 0                       # reflecting: zero normal derivative (ghost node)
    D2[0, 1] = 2 / h**2; D2[-1, -2] = 2 / h**2
    return D1.tocsr(), D2.tocsr()

def backward(A, g, n):
    lu = splu((identity(n) - 0.5 * DTP * A).tocsc()); Bm = (identity(n) + 0.5 * DTP * A).tocsr()
    h = g.copy(); lev = [h.copy()]
    for k in range(NT):
        h = lu.solve(Bm @ h)
        if (k + 1) % STORE == 0: lev.append(h.copy())
    return np.array(lev[::-1])

def experts():
    D1s, D2s = d1d2(len(SG), H_); D1q, D2q = d1d2(len(QG), H_)
    h1 = backward(diags(-DS_ * dG(SG)) @ D1s + DS_ * D2s, g1(SG), len(SG))
    h2 = backward(diags(-DQ_ * dUq(QG)) @ D1q + DQ_ * D2q, g2(QG), len(QG))
    return h1, h2

def coupled_ops(lam, extra=None):
    D1s, D2s = d1d2(len(SG), H_); D1q, D2q = d1d2(len(QG), H_)
    S, Qm = np.meshgrid(SG, QG, indexing="ij")
    bs = -DS_ * (dG(S) + dWs(S, Qm, lam)); bq = -DQ_ * (dUq(Qm) + dWq(S, Qm, lam))
    Is, Iq = identity(len(SG)), identity(len(QG))
    if extra is not None: bs, bq = bs + extra[0], bq + extra[1]
    A = diags(bs.ravel()) @ kron(D1s, Iq) + diags(bq.ravel()) @ kron(Is, D1q) + DS_ * kron(D2s, Iq) + DQ_ * kron(Is, D2q)
    return A, S, Qm

def interp2(F, s, q):
    return map_coordinates(F, [(s - SLO) / H_, (q - QLO) / H_], order=1, mode="nearest")
def interp1(f, x, lo):
    return np.interp(x, lo + H_ * np.arange(len(f)), f)

def reflect(x, lo, hi):
    x = np.where(x < lo, 2 * lo - x, x); return np.where(x > hi, 2 * hi - x, x)

def simulate(lam, N, mode, rng, h1, h2, gH=None, nstep=3000):
    """mode: 'R' coupled reference; 'Q' additive experts; 'doob' exact (gH = gradients of log H)."""
    dt = T / nstep; s = np.full(N, X0[0]); q = np.full(N, X0[1])
    lr = np.zeros(N); mis = np.zeros(N)
    rf = np.zeros(N, bool); decided = np.zeros(N, bool)          # receptor-first: q < 0 before s > SBAR
    l1g = np.log(np.maximum(h1, 1e-300)); l2g = np.log(np.maximum(h2, 1e-300))
    for n in range(nstep):
        t = n * dt; k = min(int(round(t / (DTP * STORE))), h1.shape[0] - 1)
        b0s = -DS_ * (dG(s) + dWs(s, q, lam)); b0q = -DQ_ * (dUq(q) + dWq(s, q, lam))
        u1 = 2 * DS_ * interp1(np.gradient(l1g[k], H_), s, SLO); u2 = 2 * DQ_ * interp1(np.gradient(l2g[k], H_), q, QLO)
        if mode == "R": cs, cq = 0 * s, 0 * q
        elif mode == "Q": cs, cq = u1, u2
        else: cs, cq = 2 * DS_ * interp2(gH[k, 0], s, q), 2 * DQ_ * interp2(gH[k, 1], s, q)
        mis += -0.5 * (u1 * dWs(s, q, lam) + u2 * dWq(s, q, lam)) * dt
        es, eq = rng.standard_normal(N) * np.sqrt(2 * DS_ * dt), rng.standard_normal(N) * np.sqrt(2 * DQ_ * dt)
        dsx, dqx = (b0s + cs) * dt + es, (b0q + cq) * dt + eq
        # exact Euler log ratio dR/dQhat
        lr += ((dsx - (b0s + cs) * dt)**2 - (dsx - b0s * dt)**2) / (4 * DS_ * dt) + ((dqx - (b0q + cq) * dt)**2 - (dqx - b0q * dt)**2) / (4 * DQ_ * dt)
        s, q = reflect(s + dsx, SLO, SHI), reflect(q + dqx, QLO, QHI)
        newr = ~decided & (q < 0); news = ~decided & (s > SBAR)
        rf |= newr & ~news; decided |= newr | news
    logw = np.log(g1(s) * g2(q) + 1e-300) + lr
    return logw, mis, rf, s, q

def instanton_share(lam):
    """Finite-noise MAP paths for the two orders (receptor first / ligand first); share ~ exp(-J)."""
    import jax, jax.numpy as jnp
    from scipy.optimize import minimize
    jax.config.update("jax_enable_x64", True)
    NPth = 300; dt = T / NPth
    def J(z):
        p = jnp.concatenate([jnp.array([X0]), z.reshape(NPth, 2)]); m = 0.5 * (p[1:] + p[:-1]); v = (p[1:] - p[:-1]) / dt
        s, q = m[:, 0], m[:, 1]
        Bs = jnp.exp(-s**2 / (2 * SB**2)); Bbs = jnp.exp(-(s - SBAR)**2 / (2 * SH**2))
        dGs = EB * s / SB**2 * Bs - EH * (s - SBAR) / SH**2 * Bbs
        ws = MU * (s / SB**2) * Bs * (1 + q) / 2 - lam * ((s - SBAR) / SH**2) * Bbs * (1 - q) / 2
        wq = -MU * Bs / 2 - lam * Bbs / 2
        bs = -DS_ * (dGs + ws); bq = -DQ_ * (4 * U0 * q * (q**2 - 1) + 0.5 * DELTA + wq)
        act = jnp.sum((v[:, 0] - bs)**2 / (4 * DS_) + (v[:, 1] - bq)**2 / (4 * DQ_)) * dt
        e = p[-1]
        lg = jnp.log(1 / (1 + jnp.exp(-(e[0] - 1.4) / 0.1))) + jnp.log(1 / (1 + jnp.exp((e[1] + 0.3) / 0.1)))
        return act - lg
    vg = jax.jit(jax.value_and_grad(J))
    t = np.linspace(0, 1, NPth + 1)[1:]
    out = {}
    for name, (fs, fq) in dict(receptor_first=(np.clip((t - 0.5) / 0.3, 0, 1), np.clip(t / 0.3, 0, 1)),
                               ligand_first=(np.clip(t / 0.3, 0, 1), np.clip((t - 0.5) / 0.3, 0, 1))).items():
        z0 = np.stack([0 + 1.8 * fs, 1 - 2 * fq], 1)
        r = minimize(lambda z: tuple(np.asarray(v, float) for v in vg(z)), z0.ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, maxfun=40000))
        pth = np.concatenate([[X0], r.x.reshape(NPth, 2)])
        # check the order actually realized by the optimized path
        iq = np.argmax(pth[:, 1] < 0) if np.any(pth[:, 1] < 0) else 10**9; is_ = np.argmax(pth[:, 0] > SBAR) if np.any(pth[:, 0] > SBAR) else 10**9
        out[name] = dict(J=float(r.fun), path=pth, realized="receptor_first" if iq < is_ else "ligand_first")
    Jr, Jl = out["receptor_first"]["J"], out["ligand_first"]["J"]
    return 1 / (1 + np.exp(Jr - Jl)), out

def main():
    rng = np.random.default_rng(21); t0 = time.time(); out = dict(T=T, mu=MU, x0=X0)
    h1, h2 = experts()
    out["expert_Z"] = dict(h1=interp1(h1[0], X0[0], SLO), h2=interp1(h2[0], X0[1], QLO))
    lams = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; rows = []; keep = None
    for lam in lams:
        A, S, Qm = coupled_ops(lam)
        Hl = backward(A, (g1(S) * g2(Qm)).ravel(), A.shape[0]).reshape(-1, len(SG), len(QG))
        Z = interp2(Hl[0], np.array([X0[0]]), np.array([X0[1]]))[0]
        lH = np.log(np.maximum(Hl, 1e-300)); gH = np.stack([np.gradient(lH, H_, axis=1), np.gradient(lH, H_, axis=2)], 1).astype(np.float32)
        row = dict(lam=lam, Z=Z)
        N = 4000
        for mode in ("R", "Q", "doob"):
            lw, mis, rf, sT, qT = simulate(lam, N, mode, rng, h1, h2, gH=gH)
            st = weight_stats(lw); w = np.exp(lw - lw.max()); w /= w.sum()
            st.update(Zhat=np.exp(st["logZ"]), rel=np.exp(st["logZ"]) / Z - 1, rf_weighted=float(np.sum(w * rf)),
                      rf_unweighted=float(rf.mean()))
            if mode == "Q":
                # mismatch identity: log[g1 g2 dR/dQ] = log h1(0) h2(0) + mismatch integral (continuous time)
                lhs = lw; rhs = np.log(out["expert_Z"]["h1"] * out["expert_Z"]["h2"]) + mis
                st.update(mismatch_gap_median=float(np.median(np.abs(lhs - rhs))), mismatch_corr=float(np.corrcoef(lhs, rhs)[0, 1]))
                if lam == 3.0: keep = dict(lhs=lhs, rhs=rhs)
            row[mode] = st
        sh, inst = instanton_share(lam)
        row.update(rf_instanton=sh, J_rf=inst["receptor_first"]["J"], J_lf=inst["ligand_first"]["J"],
                   realized=[inst[k]["realized"] for k in ("receptor_first", "ligand_first")])
        if lam == 3.0:
            # interaction factorization: composed backward eq. relative to Q with mismatch potential, terminal 1
            k_ = lambda t: min(int(round(t / (DTP * STORE))), h1.shape[0] - 1)
            # solve with time-dependent coefficients: march explicitly in blocks using frozen coefficients per stored level
            Sg, Qg = np.meshgrid(SG, QG, indexing="ij")
            h = np.ones(Sg.size); errs = []
            l1g = np.log(np.maximum(h1, 1e-300)); l2g = np.log(np.maximum(h2, 1e-300))
            nlev = h1.shape[0] - 1
            for j in range(nlev, 0, -1):           # backward over stored levels, STORE CN steps each with mid-level coefficients
                u1 = 2 * DS_ * np.gradient(0.5 * (l1g[j] + l1g[j - 1]), H_)[:, None] * np.ones_like(Qg)
                u2 = 2 * DQ_ * np.gradient(0.5 * (l2g[j] + l2g[j - 1]), H_)[None, :] * np.ones_like(Sg)
                Vm = 0.5 * (u1 * dWs(Sg, Qg, lam) + u2 * dWq(Sg, Qg, lam))
                Aj, _, _ = coupled_ops(lam, extra=(u1, u2)); Aj = (Aj - diags(Vm.ravel())).tocsc()
                n_ = Aj.shape[0]; lu = splu((identity(n_) - 0.5 * DTP * Aj).tocsc()); Bm = (identity(n_) + 0.5 * DTP * Aj).tocsr()
                for _ in range(STORE): h = lu.solve(Bm @ h)
            ratio = Hl[0] / (h1[0][:, None] * h2[0][None, :])
            hh = h.reshape(Sg.shape)
            region = (Hl[0] > 1e-6 * Hl[0].max())
            row["factorization_maxrel"] = float(np.max(np.abs(hh[region] / ratio[region] - 1)))
            row["factorization_at_x0"] = dict(direct=float(interp2(hh, np.array([X0[0]]), np.array([X0[1]]))[0]),
                                              ratio=float(interp2(ratio, np.array([X0[0]]), np.array([X0[1]]))[0]))
            keep.update(H0=Hl[0], inst=inst, h_int=hh, ratio=ratio)
            # exact Doob sample paths for the figure
            ps = []; s = np.full(16, X0[0]); q = np.full(16, X0[1]); dt = T / 1500; rr = np.random.default_rng(4)
            for n in range(1500):
                k = min(int(round(n * dt / (DTP * STORE))), gH.shape[0] - 1)
                bs = -DS_ * (dG(s) + dWs(s, q, lam)) + 2 * DS_ * interp2(gH[k, 0], s, q)
                bq = -DQ_ * (dUq(q) + dWq(s, q, lam)) + 2 * DQ_ * interp2(gH[k, 1], s, q)
                s = reflect(s + bs * dt + np.sqrt(2 * DS_ * dt) * rr.standard_normal(16), SLO, SHI)
                q = reflect(q + bq * dt + np.sqrt(2 * DQ_ * dt) * rr.standard_normal(16), QLO, QHI); ps.append(np.stack([s, q], 1))
            keep["paths"] = np.array(ps)
        print(f"lam={lam}: Z={Z:.3e} R ess={row['R']['ess']:.4f} Q ess={row['Q']['ess']:.3f} doob ess={row['doob']['ess']:.3f} "
              f"rf exact={row['doob']['rf_weighted']:.3f} Q-naive={row['Q']['rf_unweighted']:.3f} Q-corr={row['Q']['rf_weighted']:.3f} inst={sh:.3f} "
              f"gap={row['Q']['mismatch_gap_median']:.3f} ({time.time()-t0:.0f}s)")
        rows.append(row)
    out["rows"] = rows
    dump("e3", out)
    figures(rows, keep)
    print("elapsed", time.time() - t0)

def figures(rows, keep):
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7)); fig.subplots_adjust(wspace=0.45)
    ax = axs[0]
    Sg, Qg = np.meshgrid(SG, QG, indexing="ij")
    Phi = G(Sg) + Uq(Qg) + W(Sg, Qg, 3.0)
    ax.contourf(SG, QG, np.minimum(Phi, 8).T, levels=np.arange(-8, 8.5, 1), cmap="Greys_r", alpha=0.75)
    for p in keep["paths"].transpose(1, 0, 2)[:6]: ax.plot(p[:, 0], p[:, 1], color=C[3], lw=0.35, alpha=0.7)
    ax.plot([], [], color=C[3], lw=0.8, label="oracle Doob samples")
    for k, c, ls in (("receptor_first", C[0], "-"), ("ligand_first", C[1], "--")):
        pth = keep["inst"][k]["path"]; ax.plot(pth[:, 0], pth[:, 1], color="white", lw=3.2)
        ax.plot(pth[:, 0], pth[:, 1], color=c, ls=ls, lw=1.7, label=k.replace("_", "-") + " instanton")
    ax.plot(*X0, "o", color=INK, ms=4); ax.set_xlim(-0.6, 2.4); ax.set_ylim(-1.7, 1.7); ax.grid(False)
    ax.set_xlabel("ligand separation $s$"); ax.set_ylabel("receptor coordinate $q$")
    ax.set_title(r"landscape, Doob paths ($\lambda=3$)"); ax.legend(loc="upper right", fontsize=5.8); panel_label(ax, "a")
    ax = axs[1]
    lhs, rhs = keep["lhs"], keep["rhs"]
    ax.plot(rhs, lhs, ".", ms=1.5, color=C[0], alpha=0.5); lim = [rhs.min(), rhs.max()]; ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlabel(r"$\log h_1h_2(0)-\frac{1}{2}\int(u_1\partial_sW+u_2\partial_qW)\mathrm{d}t$", fontsize=7)
    ax.set_ylabel(r"$\log[g_1g_2\,\mathrm{d}\mathsf{R}/\mathrm{d}\mathsf{Q}]$"); ax.set_title("mismatch weight"); panel_label(ax, "b")
    ax = axs[2]
    lams = [r["lam"] for r in rows]
    ax.plot(lams, [r["doob"]["rf_weighted"] for r in rows], "o-", color=C[0], ms=4, label="oracle")
    ax.plot(lams, [r["Q"]["rf_weighted"] for r in rows], "s-", color=C[2], ms=3.5, label="experts + mismatch weight")
    ax.plot(lams, [r["Q"]["rf_unweighted"] for r in rows], "^:", color=C[1], ms=3.5, label="experts, no weight")
    ax.plot(lams, [r["rf_instanton"] for r in rows], "d--", color=C[4], ms=3.5, label=r"instantons, $e^{-J}$")
    ax.set_xlabel(r"occlusion $\lambda$"); ax.set_ylabel("receptor-first share"); ax.set_ylim(-0.03, 1.03)
    ax.set_title("mechanism map"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.2); panel_label(ax, "c")
    save(fig, "e3_mol")

if __name__ == "__main__":
    main()
