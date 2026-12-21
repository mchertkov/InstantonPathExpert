"""v3 checks for E1 (nine-bus grid), cheap ones.

1. Normalization of the fused law.  The nominal sampler returns log[g e^{-int V}] along paths of the composed SDE
   Q_bbar, so its mean is E_R[g l1 l2] = Z_beta(C=g).  The probability of a trip *under the fused law*
   P*_beta = l1 l2 R / E_R[l1 l2] is Z_beta(C=g) / Z_beta(C=1), with Z_beta(C=1) = E_Q[e^{-int V}].
   The same paths, unweighted, give the trip probability with both corrections switched on (deployed law Q_bbar).
2. Sign of det(I + Sigma A) along each discrete Riccati tube.  dressing.Engine.riccati_d uses slogdet(...)[1],
   i.e. log|det|; a negative determinant would silently corrupt the Laplace estimate.

Usage (from experiments/src):  python v3_e1_checks.py [n_batches]   -> ../data/v3_e1_checks.json
"""
import json, sys, time, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from common import DATA
import grid9 as G, dressing as D

DK, KF, S = 0.1, 0.01, 1.0


def lse_mean(a):
    """log of the sample mean of exp(a), with the relative standard error of that mean."""
    a = np.asarray(a); m = a.max(); w = np.exp(a - m); mu = w.mean()
    return float(np.log(mu) + m), float(np.sqrt(w.var() / len(w)) / mu)


def normalization(n_batches=4, batch=100000, seed=101):
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    lgs, cvs, comps_all = [], [], []
    for b in range(n_batches):
        lw, xT, comps, _ = E.sample(batch, jax.random.PRNGKey(seed + b), mode="nominal")
        lg = np.asarray(jax.scipy.special.logsumexp(jnp.asarray(comps), axis=1))
        lgs.append(lg); cvs.append(lg - lw); comps_all.append(comps)       # lw = log g - int V
    lg, cv, comps = np.concatenate(lgs), np.concatenate(cvs), np.concatenate(comps_all)
    out = {}
    out["N"] = int(len(lg))
    out["log_P_deployed_trip"], out["relerr_P_deployed"] = lse_mean(lg)          # E_Q[g]
    out["log_Z_query"], out["relerr_Z_query"] = lse_mean(lg - cv)                 # E_Q[g e^{-int V}] (as in v2)
    out["log_Z_norm"], out["relerr_Z_norm"] = lse_mean(-cv)                       # E_Q[e^{-int V}] = E_R[l1 l2]
    out["log_P_fused_trip"] = out["log_Z_query"] - out["log_Z_norm"]
    w = np.exp(-cv - (-cv).max()); out["ess_norm"] = float(w.sum()**2 / (w**2).sum() / len(w))
    out["intV_quantiles"] = {q: float(np.quantile(cv, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}
    r = np.exp(comps - comps.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    gw = np.exp(lg - lg.max()); out["shares_deployed"] = ((gw[:, None] * r).sum(0) / gw.sum()).tolist()
    return out


def riccati_signs(inst, tilt):
    """Re-run the discrete Riccati recursion of dressing.Engine.riccati_d and record sign and log|det| of
    I + Sigma A at every step."""
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); M, dt, N = m, E.dt, m.N
    path = jnp.asarray(inst["path"]); lg = M.logg_list[inst["l"]]; I = jnp.eye(M.d)
    Fm = lambda x, t: x + M.drift(x, t) * dt
    JF = jax.jacfwd(Fm); HqF = jax.hessian(lambda x, q, t: q @ Fm(x, t))
    gV = jax.grad(M.V); HV = jax.hessian(M.V)

    @jax.jit
    def back(p, A, c, x, xn, t):
        Sm = M.sigma(x); Sig = Sm @ Sm.T * dt
        G_ = jnp.linalg.solve(I + A @ Sig, I)
        pp = G_ @ p; Ap = G_ @ A; Ap = 0.5 * (Ap + Ap.T)
        sgn, lad = jnp.linalg.slogdet(I + Sig @ A)
        K = c + 0.5 * p @ Sig @ G_.T @ p - 0.5 * lad
        m0 = Fm(x, t) - xn; q = pp - Ap @ m0
        cn = K + pp @ m0 - 0.5 * m0 @ Ap @ m0 - M.V(x, t) * dt
        J = JF(x, t)
        pn = J.T @ q - gV(x, t) * dt
        An = J.T @ Ap @ J - HqF(x, q, t) + HV(x, t) * dt
        return pn, 0.5 * (An + An.T), cn, sgn, lad, jnp.linalg.eigvalsh(0.5 * (An + An.T))[0]

    xT = path[-1]; p = jax.grad(lg)(xT); A = -jax.hessian(lg)(xT); c = lg(xT)
    if tilt:
        nrm = p / (jnp.linalg.norm(p) + 1e-30); A = A - jnp.outer(nrm, nrm) * (nrm @ A @ nrm)
    sg, ld, mine, cs = [], [], [], [float(c)]
    for n in range(N - 1, -1, -1):
        p, A, c, s_, l_, e_ = back(p, A, c, path[n], path[n + 1], E.ts[n])
        sg.append(float(s_)); ld.append(float(l_)); mine.append(float(e_)); cs.append(float(c))
    sg, ld, mine = np.array(sg[::-1]), np.array(ld[::-1]), np.array(mine[::-1])
    return dict(c0=float(c), n_negative_det=int((sg < 0).sum()), first_negative_step=int(np.argmax(sg < 0)) if (sg < 0).any() else None,
                sum_half_logabsdet=float(0.5 * ld.sum()), min_eig_A_overall=float(mine.min()),
                steps_with_indefinite_A=int((mine < -1e-9).sum()))


if __name__ == "__main__":
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time(); res = {"settings": dict(dk=DK, kf=KF, s=S)}
    res["normalization"] = normalization(nb); print(json.dumps(res["normalization"], indent=1), flush=True)
    d1 = pickle.load(open(DATA / "e1g9_s1.0.pkl", "rb"))
    res["riccati"] = {}
    for i, lab in enumerate(("G2", "G3")):
        inst = dict(path=d1["inst"][i]["path"], l=i)
        for tilt in (False, True):
            r = riccati_signs(inst, tilt); res["riccati"][f"{lab}_tilt{int(tilt)}"] = r
            print(lab, "tilt" if tilt else "gauss", r, flush=True)
    res["time_s"] = time.time() - t0
    json.dump(res, open(DATA / "v3_e1_checks.json", "w"), indent=1)
    print("done %.0fs" % res["time_s"])
