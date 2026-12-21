"""v3 checks for E2 (tracer behind a cylinder, two cameras), cheap ones.

Parts (select on the command line):
  norm    For each disagreement b (s = 0.6, upper shear layer only): sample the composed SDE Q_bbar and report
          - Z_query = E_Q[g e^{-int V}]  (what v2 calls Z; the oracle solves for this),
          - Z_norm  = E_Q[e^{-int V}]    (normalization of the pooled law, <= 1),
          - P_pool  = Z_query / Z_norm   (capture probability under the pooled law),
          - P_avg   = E_Q[g]             (capture under the plain averaged drift, no penalty),
          and the upper-eddy share of each; plus capture under drift U with the penalty on (drift effect removed).
  window  Terminal-window factor of the Laplace prefactor: forward covariance C_T of the linearized nominal
          process along each instanton (b = 0), W = -1/2 log det(I + C_T / r_t^2), against c_0 + J.
  single  Single-route vs or-guides (continuous Riccati tubes, as in v2), five seeds, s = 0.6, b = 0 and 2.
  smc     Feynman-Kac SMC: nominal proposal, incremental weights e^{-V dt} (and, twisted, h_{n+1}/h_n from the
          or-mixture of tubes), adaptive systematic resampling at ESS < P/2; five seeds.

Usage (from experiments/src):  python v3_e2_checks.py norm window single smc   -> ../data/v3_e2_<part>.json
"""
import json, sys, time, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from common import DATA
import flow2 as F, dressing as D

S0 = 0.6
KEYS = [(0, "over"), (0, "under"), (1, "under"), (1, "over")]     # upper same-side, upper cross, lower same-side, lower cross
NAMES = {(0, "over"): "upper same-side", (0, "under"): "upper cross", (1, "under"): "lower same-side", (1, "over"): "lower cross"}
lse = jax.scipy.special.logsumexp


def load(tag):
    return pickle.load(open(DATA / f"e2v2_{tag}.pkl", "rb"))


def tag_of(s, b):
    return f"s{s}" if b == 0 else f"b{b}"            # the b-scan was run at s = 0.6, lower shear layer undisturbed


def lse_mean(a):
    a = np.asarray(a); m = a.max(); w = np.exp(a - m); mu = w.mean()
    return float(np.log(mu) + m), float(np.sqrt(w.var() / len(w)) / mu)


def share_up(logw, comps):
    w = np.exp(logw - logw.max()); r = np.exp(comps - comps.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return float((w * r[:, 0]).sum() / w.sum())


class FlowUdrift(F.Flow):
    """Same penalty V, but the nominal drift is the undisturbed mean flow U (drift effect of the disagreement removed)."""
    def drift_c(self, x, t=0.0):
        return self.U(x)


def sample_many(m, Np, seed, batches):
    E = D.Engine(m); out = []
    for k in range(batches):
        lw, xT, comps, _ = E.sample(Np, jax.random.PRNGKey(seed + k), mode="nominal")
        lg = np.asarray(lse(jnp.asarray(comps), axis=1)); out.append((lg, lg - lw, comps))
    return [np.concatenate([o[i] for o in out]) for i in range(3)]


def part_norm(bs=(0.5, 1.0, 1.5, 2.0, 3.0), Np=40000, batches=4):
    res = {}
    for b in bs:
        t0 = time.time()
        m = F.Flow(s=S0, b=b, blo=0.0, target="bump")
        lg, cv, comps = sample_many(m, Np, 500, batches)
        r = dict(N=int(len(lg)))
        r["log_Z_query"], r["relerr_Z_query"] = lse_mean(lg - cv)
        r["log_Z_norm"], r["relerr_Z_norm"] = lse_mean(-cv)
        r["log_P_pool"] = r["log_Z_query"] - r["log_Z_norm"]
        r["log_P_avg"], r["relerr_P_avg"] = lse_mean(lg)
        r["share_pool"] = share_up(lg - cv, comps)
        r["share_avg"] = share_up(lg, comps)
        mu = FlowUdrift(s=S0, b=b, blo=0.0, target="bump")
        lgu, cvu, compsu = sample_many(mu, Np, 900, batches)
        r["log_Z_query_Udrift"], _ = lse_mean(lgu - cvu)
        r["log_Z_norm_Udrift"], _ = lse_mean(-cvu)
        r["share_Udrift_pool"] = share_up(lgu - cvu, compsu)
        d = load(tag_of(S0, b)); r["oracle_logZ_v2"] = d["oracle"]["logZ"]; r["oracle_share_v2"] = d["oracle"]["share_up"]
        r["time_s"] = time.time() - t0; res[str(b)] = r
        print("b", b, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    d0 = load(tag_of(S0, 0.0)); res["0.0"] = dict(oracle_logZ_v2=d0["oracle"]["logZ"], oracle_share_v2=d0["oracle"]["share_up"],
                                                  log_Z_norm=0.0, note="V = 0 at b = 0")
    return res


def part_window(ss=(1.0, 0.8, 0.6, 0.45)):
    res = {}
    for s in ss:
        d = load(tag_of(s, 0.0)); m = F.Flow(s=s, b=0.0, blo=0.0, target="bump"); dt = m.T / m.N
        Jf = jax.jit(jax.jacfwd(lambda x: x + m.drift(x) * dt)); sig = jax.jit(m.sigma)
        for key in KEYS:
            path = d["inst"][key]["path"]; C = np.zeros((2, 2))
            for n in range(m.N):
                Jn = np.asarray(Jf(jnp.asarray(path[n]))); Sn = np.asarray(sig(jnp.asarray(path[n])))
                C = Jn @ C @ Jn.T + Sn @ Sn.T * dt
            W = -0.5 * np.linalg.slogdet(np.eye(2) + C / m.rt**2)[1]
            J, lap = d["inst"][key]["J"], d["inst"][key]["laplace"]
            res[f"s{s} {NAMES[key]}"] = dict(s=s, route=NAMES[key], J=J, laplace=lap, prefactor=lap + J, window=float(W),
                                             path_part=float(lap + J - W), endpoint_sd=np.sqrt(np.linalg.eigvalsh(C)).tolist())
            print(s, NAMES[key], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[f's{s} {NAMES[key]}'].items()}, flush=True)
    return res


def tubes_for(m, d, keys):
    E = D.Engine(m)
    return [E.riccati(dict(path=d["inst"][k]["path"], l=k[0])) for k in keys]


def part_single(Np=40000, seeds=(1, 2, 3, 4, 5)):
    res = {}
    cases = {0.0: {"one tube (upper same-side)": [(0, "over")], "two same-side tubes": [(0, "over"), (1, "under")]},
             2.0: {"one tube (dominant, lower same-side)": [(1, "under")], "two same-side tubes": [(0, "over"), (1, "under")]}}
    for b, guides in cases.items():
        d = load(tag_of(S0, b)); m = F.Flow(s=S0, b=b, blo=0.0, target="bump"); E = D.Engine(m)
        allt = dict(zip(KEYS, tubes_for(m, d, KEYS)))
        exact = d["doob"]["logZ"]
        for name, keys in guides.items():
            rows = []
            for sd in seeds:
                lw, xT, comps, _ = E.sample(Np, jax.random.PRNGKey(1000 + sd), tubes=[allt[k] for k in keys], mode="tubes")
                st = D.stats(lw, comps); rows.append(dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], share_up=float(st["shares"][0])))
            lz = np.array([r["logZ"] for r in rows]); es = np.array([r["ess"] for r in rows])
            res[f"b{b} {name}"] = dict(b=b, guide=name, exact_logZ=exact, exact_share_up=d["doob"]["shares"][0], runs=rows,
                                      logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), ess_mean=float(es.mean()))
            print(f"b={b} {name}: logZ {lz.mean():.3f} +- {lz.std(ddof=1):.3f} (exact {exact:.3f}), ess {es.mean():.4f}, "
                  f"share_up {np.mean([r['share_up'] for r in rows]):.3f}", flush=True)
    return res


def smc_run(m, P, key, tubes=None, ess_frac=0.5):
    dt, N = m.T / m.N, m.N
    drift = jax.vmap(m.drift, (0, None)); sig = jax.vmap(m.sigma); Vf = jax.vmap(m.V, (0, None)); post = jax.vmap(m.post)
    if tubes:
        TP = jnp.asarray(np.stack([t["path"] for t in tubes])); TPp = jnp.asarray(np.stack([t["p"] for t in tubes]))
        TA = np.stack([t["A"] for t in tubes]); w_, V_ = np.linalg.eigh(TA)
        TA = jnp.asarray(np.einsum("lnij,lnj,lnkj->lnik", V_, np.maximum(w_, 0), V_)); TC = jnp.asarray(np.stack([t["c"] for t in tubes]))
        def logh(x, n):
            dx = x[None] - TP[:, n]
            return lse(TC[:, n] + jnp.einsum("ld,ld->l", TPp[:, n], dx) - 0.5 * jnp.einsum("ld,lde,le->l", dx, TA[:, n], dx))
    else:
        def logh(x, n): return 0.0
    LH = jax.vmap(logh, (0, None))
    lgT = jax.vmap(lambda x: lse(jnp.array([lg(x) for lg in m.logg_list])))

    def systematic(k, lw):
        w = jnp.exp(lw - lw.max()); c = jnp.cumsum(w) / w.sum()
        u = (jnp.arange(P) + jax.random.uniform(k)) / P
        return jnp.clip(jnp.searchsorted(c, u), 0, P - 1)

    def step(carry, n):
        X, lw, logZ, key, nres = carry
        key, k1, k2 = jax.random.split(key, 3)
        z = jax.random.normal(k1, (P, m.m)); S = sig(X)
        Xn = post(X + drift(X, n * dt) * dt + jnp.einsum("pij,pj->pi", S, z) * jnp.sqrt(dt))
        lw = lw - Vf(X, n * dt) * dt + LH(Xn, n + 1) - LH(X, n)
        w = jnp.exp(lw - lw.max()); ess = w.sum()**2 / (w**2).sum()
        def res_(a):
            X_, lw_, lz_, nr_ = a
            idx = systematic(k2, lw_)
            return X_[idx], jnp.zeros(P), lz_ + lse(lw_) - jnp.log(P), nr_ + 1
        X, lw, logZ, nres = jax.lax.cond(ess < ess_frac * P, res_, lambda a: a, (Xn, lw, logZ, nres))
        return (X, lw, logZ, key, nres), ess / P

    X0 = jnp.tile(m.x0[None], (P, 1))
    lh0 = logh(m.x0, 0)
    (XT, lw, logZ, _, nres), esss = jax.lax.scan(step, (X0, jnp.zeros(P), 0.0, key, 0), jnp.arange(N))
    lw = lw + lgT(XT) - LH(XT, N)
    w = jnp.exp(lw - lw.max())
    return float(logZ + lse(lw) - jnp.log(P) + lh0), int(nres), float(w.sum()**2 / (w**2).sum() / P)


def part_smc(P=40000, seeds=(1, 2, 3, 4, 5)):
    res = {}
    for s, b in ((0.6, 0.0), (0.6, 2.0), (0.45, 0.0)):
        d = load(tag_of(s, b)); m = F.Flow(s=s, b=b, blo=0.0, target="bump")
        tubes = tubes_for(m, d, KEYS)
        variants = {"FK-SMC (V only)": None, "twisted FK-SMC (or-mixture of tubes)": tubes} if b > 0 else \
                   {"twisted FK-SMC (or-mixture of tubes)": tubes}
        for name, tb in variants.items():
            rows = []
            for sd in seeds:
                t0 = time.time()
                lz, nres, ess = smc_run(m, P, jax.random.PRNGKey(2000 + sd), tubes=tb)
                rows.append(dict(logZ=lz, n_resample=nres, final_ess=ess, time_s=time.time() - t0))
            lz = np.array([r["logZ"] for r in rows])
            res[f"s{s} b{b} {name}"] = dict(s=s, b=b, method=name, exact_logZ=d["doob"]["logZ"], runs=rows,
                                           logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)))
            print(f"s={s} b={b} {name}: logZ {lz.mean():.3f} +- {lz.std(ddof=1):.3f} (exact {d['doob']['logZ']:.3f}); "
                  f"resamplings {np.mean([r['n_resample'] for r in rows]):.0f}; {np.mean([r['time_s'] for r in rows]):.0f}s/run", flush=True)
    return res


def smc_guided_run(m, P, key, tubes, ess_frac=0.5, shifts=(0,)):
    """Guided and twisted FK-SMC (as for E1): proposal = the tube guide's drift shift S^T grad psi_n(x), twist =
    psi_n(x) = log of the or-mixture of tube quadratics (PSD-clamped); incremental weight = Girsanov term - V dt +
    psi_{n+1}(x_{n+1}) - psi_n(x_n); systematic resampling at ESS < ess_frac P; final factor log g - psi_N.
    Returns (logZ, number of resamplings, final ESS/N, upper share)."""
    dt, N = m.T / m.N, m.N
    TP = jnp.asarray(np.stack([t["path"] for t in tubes])); TPp = jnp.asarray(np.stack([t["p"] for t in tubes]))
    TA = np.stack([t["A"] for t in tubes]); w_, V_ = np.linalg.eigh(TA)
    TA = jnp.asarray(np.einsum("lnij,lnj,lnkj->lnik", V_, np.maximum(w_, 0), V_)); TC = jnp.asarray(np.stack([t["c"] for t in tubes]))

    SH = jnp.asarray(np.asarray(shifts, int))

    def psi(x, n):              # or-mixture over tubes and over time-shifted copies of each tube (phase lag/lead)
        ns = jnp.clip(n + SH, 0, N)
        dx = x[None, None] - TP[:, ns]
        return lse(TC[:, ns] + jnp.einsum("lkd,lkd->lk", TPp[:, ns], dx) - 0.5 * jnp.einsum("lkd,lkde,lke->lk", dx, TA[:, ns], dx)) - jnp.log(len(shifts))
    gpsi = jax.grad(psi)

    def prop(x, n, z):
        S = m.sigma(x); b = m.drift(x, n * dt); v = S.T @ gpsi(x, n)
        xn = m.post(x + (b + S @ v) * dt + S @ z * jnp.sqrt(dt))
        inc = -v @ z * jnp.sqrt(dt) - 0.5 * v @ v * dt - m.V(x, n * dt) * dt + psi(xn, n + 1) - psi(x, n)
        return xn, inc
    propb = jax.vmap(prop, (0, None, 0)); PS = jax.vmap(psi, (0, None))
    lgc = jax.vmap(lambda x: jnp.array([lg(x) for lg in m.logg_list]))

    def systematic(k, lw):
        w = jnp.exp(lw - lw.max()); c = jnp.cumsum(w) / w.sum()
        u = (jnp.arange(P) + jax.random.uniform(k)) / P
        return jnp.clip(jnp.searchsorted(c, u), 0, P - 1)

    def step(carry, n):
        X, lw, logZ, key, nres = carry
        key, k1, k2 = jax.random.split(key, 3)
        Xn, inc = propb(X, n, jax.random.normal(k1, (P, m.m)))
        lw = lw + inc
        w = jnp.exp(lw - lw.max()); ess = w.sum()**2 / (w**2).sum()
        def res_(a):
            X_, lw_, lz_, nr_ = a
            idx = systematic(k2, lw_)
            return X_[idx], jnp.zeros(P), lz_ + lse(lw_) - jnp.log(P), nr_ + 1
        X, lw, logZ, nres = jax.lax.cond(ess < ess_frac * P, res_, lambda a: a, (Xn, lw, logZ, nres))
        return (X, lw, logZ, key, nres), ess / P

    run = jax.jit(lambda k: jax.lax.scan(step, (jnp.tile(m.x0[None], (P, 1)), jnp.zeros(P), 0.0, k, 0), jnp.arange(N)))
    (XT, lw, logZ, _, nres), _ = run(key)
    comps = lgc(XT); lgT = lse(comps, axis=1)
    lwf = lw + lgT - PS(XT, N); w = np.exp(np.asarray(lwf - lwf.max()))
    r_up = np.exp(np.asarray(comps[:, 0] - lgT))
    return (float(logZ + lse(lwf) - jnp.log(P) + psi(m.x0, 0)), int(nres), float(w.sum()**2 / (w**2).sum() / P),
            float((w * r_up).sum() / w.sum()))


def part_gsmc(P=40000, seeds=(1, 2, 3, 4, 5)):
    """Guided and twisted FK-SMC for E2 over the noise scan (b = 0) and the disagreement scan (s = 0.6), against the
    exact Doob answer and the oracle upper share.  Saved to ../data/v3_e2_gsmc.json."""
    res = {}
    cases = [(s, 0.0) for s in (1.0, 0.8, 0.6, 0.45)] + [(0.6, b) for b in (0.5, 1.0, 1.5, 2.0, 3.0)]
    for s, b in cases:
        d = load(tag_of(s, b)); m = F.Flow(s=s, b=b, blo=0.0, target="bump")
        tubes = tubes_for(m, d, KEYS); rows = []
        for sd in seeds:
            t0 = time.time()
            lz, nres, ess, up = smc_guided_run(m, P, jax.random.PRNGKey(4000 + sd), tubes)
            rows.append(dict(logZ=lz, n_resample=nres, final_ess=ess, share_up=up, time_s=time.time() - t0))
        lz = np.array([r["logZ"] for r in rows]); up = np.array([r["share_up"] for r in rows])
        orc = d.get("oracle", {}); orc_up = orc.get("share_up", orc.get("shares", [None])[0] if isinstance(orc, dict) and "shares" in orc else None)
        res[f"s{s} b{b}"] = dict(s=s, b=b, exact_logZ=float(d["doob"]["logZ"]), runs=rows, logZ_mean=float(lz.mean()),
                                 logZ_sd=float(lz.std(ddof=1)), share_up_mean=float(up.mean()), share_up_sd=float(up.std(ddof=1)),
                                 oracle_share_up=None if orc_up is None else float(orc_up))
        print(f"s={s} b={b}: logZ {lz.mean():.3f} +- {lz.std(ddof=1):.3f} (exact {d['doob']['logZ']:.3f}); up {up.mean():.3f} +- {up.std(ddof=1):.3f}"
              f" (oracle {orc_up}); resamplings {np.mean([r['n_resample'] for r in rows]):.0f}; final ESS/N "
              f"{np.min([r['final_ess'] for r in rows]):.2f}-{np.max([r['final_ess'] for r in rows]):.2f}; {np.mean([r['time_s'] for r in rows]):.0f}s/run", flush=True)
    return res


def part_gsmc_shift(P=40000, seeds=(1, 2, 3), s=0.6, b=0.0):
    """Guided and twisted SMC with the twist widened along the phase of the eddies: or-mixture over time-shifted copies
    of each tube.  Saved to ../data/v3_e2_gsmc_shift.json."""
    d = load(tag_of(s, b)); m = F.Flow(s=s, b=b, blo=0.0, target="bump"); tubes = tubes_for(m, d, KEYS); res = {}
    for sh in ((0,), (-20, -10, 0, 10, 20), (-60, -40, -20, 0, 20, 40, 60), (-120, -80, -40, 0, 40, 80, 120)):
        rows = [dict(zip(("logZ", "n_resample", "final_ess", "share_up"), smc_guided_run(m, P, jax.random.PRNGKey(5000 + sd), tubes, shifts=sh))) for sd in seeds]
        lz = np.array([r["logZ"] for r in rows])
        res[str(sh)] = dict(shifts=list(sh), runs=rows, logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), exact_logZ=float(d["doob"]["logZ"]))
        print("shifts", sh, "logZ %.3f +- %.3f (exact %.3f)" % (lz.mean(), lz.std(ddof=1), d["doob"]["logZ"]),
              "resamplings", [r["n_resample"] for r in rows], "up", [round(r["share_up"], 3) for r in rows], flush=True)
    return res


if __name__ == "__main__":
    parts = sys.argv[1:] or ["norm", "window", "single", "smc"]
    fns = dict(norm=part_norm, window=part_window, single=part_single, smc=part_smc, gsmc=part_gsmc, gsmc_shift=part_gsmc_shift)
    for p in parts:
        t0 = time.time(); r = fns[p](); r["_time_s"] = time.time() - t0
        json.dump(r, open(DATA / f"v3_e2_{p}.json", "w"), indent=1, default=float)
        print(p, "done %.0fs" % r["_time_s"], flush=True)
