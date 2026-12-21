"""v3: E1 noise scan and Laplace diagnostics.

The noise level s scales the mechanical-power and load noise; the experts u1, u2 and the trip threshold are fixed, so
theta_k ~ 1/s and V ~ 1/s^2: the whole log-weight of a path scales like 1/s^2 apart from the soft trip indicator,
which is the weak-noise limit in which the instanton picture should become exact.

Parts (command line):
  core S   for noise level S: reference / expert / deployed / fused probabilities with the fused-law normalization
           (nominal sampling), instantons for the G2 and G3 trips (as in e1_grid9.py), discrete Riccati Laplace
           estimates, the tube guide, and adaptive (cross-entropy) refinement started from the tubes, whose final
           control is then run with five seeds; saved to ../data/v3_e1_scan_s{S}.pkl
  hess S   full Hessian of the discrete action J(xi) = |xi|^2/2 + sum V dt - log g_l(x_N) in the 6000 noise
           variables at each instanton; spectrum, Laplace estimate -J - 1/2 log det H (an independent check of the
           Riccati recursion); saved to ../data/v3_e1_hess_s{S}.json
  znorm S  the normalization Z_beta[1] by adaptive refinement (for noise levels where brute force fails);
           saved to ../data/v3_e1_znorm_s{S}.json
  cmc S    conditional Monte Carlo of log h(t_n, x*_n) = log E[g_l e^{-int_{t_n}^T V} | X_{t_n} = x*_n] along each
           instanton, against the Riccati value c_n; saved to ../data/v3_e1_cmc_s{S}.json
  laplace S  discrete Riccati Laplace with the corrected constant term (v3 fix in dressing.py); saved to
           ../data/v3_e1_laplace_s{S}.json
  tubes2 S the tube guide rebuilt with the corrected recursion, five seeds; ../data/v3_e1_tubes2_s{S}.json
  prep1 1  for S = 1: assemble the core results from the v2 run and v3_e1_checks.json instead of rerunning them.
  ce2, route, minima  adaptive refinement from the corrected tubes; one tube per route; multi-start instanton search
  lis S    Gaussian (Laplace) proposal in noise space from the full Hessian, exact weights (fails: ESS ~1e-3)
  tlap S   threshold-aware dressing: Gaussian of F - l'h, exact integral of the soft trip indicator along the event
           coordinate (tlis S also samples that model; fails as a sampler like lis)
  family S dressed instantons conditioned on the relay heat h' (narrow windows), integrated over h' against g
  soft S   anharmonicity of the three softest Hessian modes (straight and relaxed profiles)
  smc S    guided (tube mean shift) and twisted (log of the tube mixture) Feynman-Kac SMC with adaptive resampling
For S = 1.0 the instantons of the v2 run (e1g9_s1.0.pkl) are reused.
"""
import json, sys, time, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from common import DATA
import grid9 as G, dressing as D

DK, KF = 0.1, 0.01
lse = jax.scipy.special.logsumexp


def lse_mean(a):
    a = np.asarray(a); m = a.max(); w = np.exp(a - m); mu = w.mean()
    return float(np.log(mu) + m), float(np.sqrt(w.var() / len(w)) / mu), float(w.sum()**2 / (w**2).sum() / len(w))


def nominal_runs(m, Np, seed):
    E = D.Engine(m); lgs, lws, cs = [], [], []
    for b in range(max(1, Np // 100000)):
        lw, xT, c, _ = E.sample(min(Np, 100000), jax.random.PRNGKey(seed + b), mode="nominal")
        lg = np.asarray(lse(jnp.asarray(c), axis=1)); lgs.append(lg); lws.append(lw); cs.append(c)
    return np.concatenate(lgs), np.concatenate(lws), np.concatenate(cs)


def shares_of(logw, comps):
    w = np.exp(logw - logw.max()); r = np.exp(comps - comps.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return ((w[:, None] * r).sum(0) / w.sum()).tolist()


def instantons(m, E):
    insts = []
    for l in (0, 1):
        best = None
        for init in range(3):                                   # same three initial guesses as e1_grid9.py
            xi0 = np.zeros((m.N, 6))
            if init == 0: xi0[:, 5] = 0.3
            if init == 1: xi0[:300, 1 + l] = -1.0
            if init == 2: xi0[:300, 3 + l] = 1.0
            inst = E.instanton(xi0, l, maxiter=5000)
            if best is None or inst["J"] < best["J"]: best = inst
        insts.append(best)
    return insts


def part_core(S):
    t0 = time.time(); out = dict(s=S, dk=DK, kf=KF)
    # probabilities: reference, experts (exact sampling, soft trip indicator), deployed and fused (composed SDE)
    for lab, dk, kf, beta in (("R", 0, 0, (1, 1)), ("P1", DK, 0, (1, 0)), ("P2", 0, KF, (0, 1))):
        lg, lw, c = nominal_runs(G.Grid9(dk=dk, kf=kf, beta=beta, s=S), 100000, 11)
        z, re, ess = lse_mean(lg); out[lab] = dict(logP=z, relerr=re, ess=ess, shares=shares_of(lg, c))
        print(lab, out[lab], "%.0fs" % (time.time() - t0), flush=True)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    lg, lw, c = nominal_runs(m, 400000, 101); cv = lg - lw
    z, re, ess = lse_mean(lg); out["deployed"] = dict(logP=z, relerr=re, ess=ess, shares=shares_of(lg, c))
    z, re, ess = lse_mean(-cv); out["Znorm"] = dict(logZ=z, relerr=re, ess=ess, intV_median=float(np.median(cv)))
    z, re, ess = lse_mean(lw); out["Zg_bruteforce"] = dict(logZ=z, relerr=re, ess=ess, shares=shares_of(lw, c))
    print("deployed", out["deployed"], "\nZnorm", out["Znorm"], "\nZg brute force", out["Zg_bruteforce"], "%.0fs" % (time.time() - t0), flush=True)
    # instantons and Riccati tubes
    if S == 1.0:
        d1 = pickle.load(open(DATA / "e1g9_s1.0.pkl", "rb"))
        insts = [dict(xi=i["xi"], path=i["path"], J=i["J"], l=l) for l, i in enumerate(d1["inst"])]
    else:
        insts = instantons(m, E)
    out["inst"] = [dict(J=i["J"], xi=i["xi"], path=i["path"], parts=E.action_parts(i), l=i["l"]) for i in insts]
    tg = [E.riccati_d(i) for i in insts]; tt = [E.riccati_d(i, tilt=True) for i in insts]
    out["laplace"] = [t["logZ_laplace"] for t in tg]; out["c_gauss"] = [t["c"] for t in tg]
    print("J", [round(i["J"], 3) for i in insts], "parts", [out["inst"][k]["parts"] for k in (0, 1)], "Laplace", np.round(out["laplace"], 3), "%.0fs" % (time.time() - t0), flush=True)
    lw, xT, c, _ = E.sample(40000, jax.random.PRNGKey(3), tubes=tt, mode="dtubes")
    st = D.stats(lw, c); out["tubes"] = dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], shares=np.asarray(st["shares"]).tolist())
    print("tubes", out["tubes"], "%.0fs" % (time.time() - t0), flush=True)
    # adaptive refinement from the tubes (as grid_ce_tubes.py), then the final control with five seeds
    hist, ctrl = D.ce_refine(m, jax.random.PRNGKey(5), P=30000, iters=6, window=50, init=D.tube_ctrl(m, tt),
                             affine_from=3, monotone=True)
    out["ce_hist"] = [dict(logZ=h["logZ"], ess=h["ess"], relerr=h["relerr"], shares=np.asarray(h["shares"]).tolist()) for h in hist]
    fin = []
    for sd in range(5):
        lw, comps, _ = D.ce_paths(m, jax.random.PRNGKey(700 + sd), ctrl, P=20000, nrec=1)
        st = D.stats(lw, comps); fin.append(dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], shares=np.asarray(st["shares"]).tolist()))
        print("  CE final seed", sd, fin[-1], flush=True)
    out["ce_final"] = fin; out["time"] = time.time() - t0
    pickle.dump(out, open(DATA / f"v3_e1_scan_s{S}.pkl", "wb")); print("core done %.0fs" % out["time"], flush=True)


def part_prep1(S=1.0):
    """For S = 1 only: assemble v3_e1_scan_s1.0.pkl from the v2 run (e1g9_s1.0.pkl, its instantons, brute-force
    and tube-refined estimates) and v3_e1_checks.json (normalization, deployed law), plus the Riccati values c_n,
    instead of repeating the whole core run."""
    d1 = pickle.load(open(DATA / "e1g9_s1.0.pkl", "rb")); v3 = json.load(open(DATA / "v3_e1_checks.json"))["normalization"]
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=1.0); E = D.Engine(m)
    insts = [dict(xi=i["xi"], path=i["path"], J=i["J"], l=l) for l, i in enumerate(d1["inst"])]
    tg = [E.riccati_d(i) for i in insts]
    out = dict(s=1.0, dk=DK, kf=KF, source="v2 run e1g9_s1.0.pkl + v3_e1_checks.json",
               R=dict(logP=d1["R"]["logZ"], relerr=d1["R"]["relerr"], shares=d1["R"]["shares"]),
               P1=dict(logP=d1["P1"]["logZ"], relerr=d1["P1"]["relerr"], shares=d1["P1"]["shares"]),
               P2=dict(logP=d1["P2"]["logZ"], relerr=d1["P2"]["relerr"], shares=d1["P2"]["shares"]),
               deployed=dict(logP=v3["log_P_deployed_trip"], relerr=v3["relerr_P_deployed"], shares=v3["shares_deployed"]),
               Znorm=dict(logZ=v3["log_Z_norm"], relerr=v3["relerr_Z_norm"], ess=v3["ess_norm"], intV_median=v3["intV_quantiles"]["0.5"]),
               Zg_bruteforce=dict(logZ=d1["Pstar"]["logZ"], relerr=d1["Pstar"]["relerr"], ess=d1["Pstar"]["ess"], shares=d1["Pstar"]["shares"]),
               inst=[dict(J=i["J"], xi=i["xi"], path=i["path"], parts=E.action_parts(i), l=i["l"]) for i in insts],
               laplace=[t["logZ_laplace"] for t in tg], c_gauss=[t["c"] for t in tg],
               tubes=dict(logZ=d1["tubes"]["logZ"], ess=d1["tubes"]["ess"], relerr=d1["tubes"]["relerr"], shares=d1["tubes"]["shares"]),
               ce_final=[d1["ce_tubes"]["final"]])
    rep = json.load(open(DATA / "replications_summary.json")) if os.path.exists(DATA / "replications_summary.json") else None
    out["replications"] = rep
    pickle.dump(out, open(DATA / "v3_e1_scan_s1.0.pkl", "wb")); print("prep1 done", out["laplace"])


def load_insts(S):
    d = pickle.load(open(DATA / f"v3_e1_scan_s{S}.pkl", "rb"))
    return d, [dict(xi=i["xi"], path=i["path"], J=i["J"], l=i["l"]) for i in d["inst"]]


def part_hess(S, chunk=100):
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); res = {}
    for inst in insts:
        l = inst["l"]; shape = inst["xi"].shape; n = int(np.prod(shape))
        f = lambda z: E._J(z.reshape(shape), l)
        g = jax.grad(f); x0 = jnp.asarray(inst["xi"].ravel())
        hvp = jax.jit(jax.vmap(lambda v: jax.jvp(g, (x0,), (v,))[1]))
        H = np.zeros((n, n)); I = np.eye(n)
        for k in range(0, n, chunk):
            H[:, k:k + chunk] = np.asarray(hvp(jnp.asarray(I[k:k + chunk]))).T
        H = 0.5 * (H + H.T); gnorm = float(jnp.linalg.norm(g(x0)))
        lam = np.linalg.eigvalsh(H)
        r = dict(route=["G2", "G3"][l], J=float(f(x0)), grad_norm=gnorm, n_negative=int((lam <= 0).sum()),
                 lam_smallest=lam[:10].tolist(), lam_largest=lam[-10:].tolist(),
                 n_below_0_5=int((lam < 0.5).sum()), n_above_2=int((lam > 2).sum()),
                 half_logdet=float(0.5 * np.sum(np.log(np.abs(lam)))), riccati_laplace_v2=d["laplace"][l],
                 riccati_laplace_fixed=float(E.riccati_d(inst)["logZ_laplace"]))
        r["laplace_xi"] = -r["J"] - r["half_logdet"]
        hist_edges = [0, 0.1, 0.5, 0.9, 1.1, 2, 5, 20, 100, 1e9]
        r["lam_histogram"] = dict(edges=hist_edges, counts=np.histogram(lam, bins=hist_edges)[0].tolist())
        res[r["route"]] = r
        print(r["route"], {k: v for k, v in r.items() if k not in ("lam_histogram",)}, "%.0fs" % (time.time() - t0), flush=True)
    json.dump(res, open(DATA / f"v3_e1_hess_s{S}.json", "w"), indent=1)


def part_laplace(S):
    """Discrete Riccati Laplace estimates with the corrected constant term (dressing.py, v3), per route and total,
    against the bare action; saved to ../data/v3_e1_laplace_s{S}.json."""
    d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    c0 = [float(E.riccati_d(i)["logZ_laplace"]) for i in insts]; J = [i["J"] for i in insts]
    out = dict(s=S, J=J, laplace_fixed=c0, laplace_v2=d["laplace"],
               total_fixed=float(np.logaddexp(*c0)), total_v2=float(np.logaddexp(*d["laplace"])),
               bare_total=float(np.logaddexp(-J[0], -J[1])),
               share_G2_fixed=float(1 / (1 + np.exp(c0[1] - c0[0]))), share_G2_bare=float(1 / (1 + np.exp(J[0] - J[1]))))
    json.dump(out, open(DATA / f"v3_e1_laplace_s{S}.json", "w"), indent=1); print(out, flush=True)


def part_tubes2(S, P=40000, seeds=5):
    """Tube guide (or-mixture of tilted discrete Riccati tubes) rebuilt with the corrected constant term, five
    seeds; exact weights.  Saved to ../data/v3_e1_tubes2_s{S}.json."""
    d, insts = load_insts(S); t0 = time.time()
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    tt = [E.riccati_d(i, tilt=True) for i in insts]; rows = []
    for sd in range(seeds):
        lw, xT, c, _ = E.sample(P, jax.random.PRNGKey(300 + sd), tubes=tt, mode="dtubes")
        st = D.stats(lw, c); rows.append(dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], shares=np.asarray(st["shares"]).tolist()))
        print("tubes2 seed", sd, rows[-1], "%.0fs" % (time.time() - t0), flush=True)
    lz = np.array([r["logZ"] for r in rows]); sh = np.array([r["shares"][0] for r in rows])
    out = dict(s=S, runs=rows, logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), share_G2_mean=float(sh.mean()),
               share_G2_sd=float(sh.std(ddof=1)), ess_mean=float(np.mean([r["ess"] for r in rows])))
    json.dump(out, open(DATA / f"v3_e1_tubes2_s{S}.json", "w"), indent=1); print("tubes2", {k: v for k, v in out.items() if k != "runs"}, flush=True)


def part_ce2(S):
    """Adaptive (cross-entropy) refinement started from the corrected tube guide, same settings as part_core, then
    the final control with five seeds; exact weights.  An estimate of log Z_(1,1)[g] independent of the tube
    guide itself.  Saved to ../data/v3_e1_ce2_s{S}.json."""
    d, insts = load_insts(S); t0 = time.time()
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    tt = [E.riccati_d(i, tilt=True) for i in insts]
    hist, ctrl = D.ce_refine(m, jax.random.PRNGKey(5), P=30000, iters=6, window=50, init=D.tube_ctrl(m, tt),
                             affine_from=3, monotone=True)
    fin = []
    for sd in range(5):
        lw, comps, _ = D.ce_paths(m, jax.random.PRNGKey(900 + sd), ctrl, P=20000, nrec=1)
        st = D.stats(lw, comps); fin.append(dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], shares=np.asarray(st["shares"]).tolist()))
        print("  CE2 final seed", sd, fin[-1], "%.0fs" % (time.time() - t0), flush=True)
    lz = np.array([r["logZ"] for r in fin]); sh = np.array([r["shares"][0] for r in fin])
    out = dict(s=S, ce_hist=[dict(logZ=h["logZ"], ess=h["ess"], relerr=h["relerr"], shares=np.asarray(h["shares"]).tolist()) for h in hist],
               final=fin, logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), share_G2_mean=float(sh.mean()),
               share_G2_sd=float(sh.std(ddof=1)), time=time.time() - t0)
    json.dump(out, open(DATA / f"v3_e1_ce2_s{S}.json", "w"), indent=1)
    print("ce2", {k: v for k, v in out.items() if k not in ("final", "ce_hist")}, flush=True)


def part_route(S, P=40000, seeds=5):
    """Route-stratified estimate: for each instanton, a single tilted tube (corrected recursion) as the guide, and only
    the trips at that route's transformer counted; Z = Z_G2 + Z_G3.  Exact weights; a check of the or-mixture tube
    guide that avoids its responsibilities.  Saved to ../data/v3_e1_route_s{S}.json."""
    d, insts = load_insts(S); t0 = time.time()
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
    tt = [E.riccati_d(i, tilt=True) for i in insts]; rows = []
    for sd in range(seeds):
        part = []
        for r in (0, 1):
            lw, xT, c, _ = E.sample(P, jax.random.PRNGKey(500 + 10 * sd + r), tubes=[tt[r]], mode="dtubes")
            st = D.stats(lw, c); sh = np.asarray(st["shares"])
            part.append(dict(logZr=float(st["logZ"] + np.log(max(sh[r], 1e-300))), ess=st["ess"], relerr=st["relerr"], share_own=float(sh[r])))
        lz = float(np.logaddexp(part[0]["logZr"], part[1]["logZr"]))
        rows.append(dict(logZ=lz, share_G2=float(np.exp(part[0]["logZr"] - lz)), routes=part))
        print("route seed", sd, rows[-1], "%.0fs" % (time.time() - t0), flush=True)
    lz = np.array([r["logZ"] for r in rows]); sh = np.array([r["share_G2"] for r in rows])
    out = dict(s=S, runs=rows, logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), share_G2_mean=float(sh.mean()), share_G2_sd=float(sh.std(ddof=1)))
    json.dump(out, open(DATA / f"v3_e1_route_s{S}.json", "w"), indent=1); print("route", {k: v for k, v in out.items() if k != "runs"}, flush=True)


def part_minima(S, nrand=4):
    """Are there more than two instantons?  For each trip route, minimize the discrete action from many initial
    guesses (the three standard ones, pulses at later times, random starts), keep the distinct local minima, and dress
    each with the corrected discrete Riccati recursion.  Saved to ../data/v3_e1_minima_s{S}.json."""
    t0 = time.time(); m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); N = m.N
    rng = np.random.default_rng(17); res = []
    for l in (0, 1):
        inits = []
        for init in range(3):                                   # the standard three
            xi0 = np.zeros((N, 6))
            if init == 0: xi0[:, 5] = 0.3
            if init == 1: xi0[:300, 1 + l] = -1.0
            if init == 2: xi0[:300, 3 + l] = 1.0
            inits.append(("std%d" % init, xi0))
        for a, b in ((300, 600), (600, 900), (300, 1000)):      # forcing pulses later in the window
            for ch, sg in ((1 + l, -1.0), (3 + l, 1.0), (5, 1.0)):
                xi0 = np.zeros((N, 6)); xi0[a:b, ch] = sg; inits.append(("pulse%d-%d-ch%d" % (a, b, ch), xi0))
        xi0 = np.zeros((N, 6)); xi0[:, 5] = -0.3; inits.append(("dcdip", xi0))
        for k in range(nrand):
            inits.append(("rand%d" % k, 0.3 * rng.standard_normal((N, 6))))
        found = []
        for name, xi0 in inits:
            inst = E.instanton(xi0, l, maxiter=5000); J = float(inst["J"])
            new = all(abs(J - f["J"]) > 1e-3 or np.abs(np.asarray(inst["path"]) - f["path"]).max() > 1e-2 for f in found)
            print("route", l, name, "J %.4f" % J, "new" if new else "", "%.0fs" % (time.time() - t0), flush=True)
            if new:
                tb = E.riccati_d(dict(xi=inst["xi"], path=inst["path"], l=l))
                found.append(dict(J=J, path=np.asarray(inst["path"]), laplace=float(tb["logZ_laplace"]), init=name, l=l))
        res += found
    out = dict(s=S, minima=[dict(l=f["l"], J=f["J"], laplace=f["laplace"], init=f["init"]) for f in res],
               laplace_all=float(np.logaddexp.reduce([f["laplace"] for f in res])),
               bare_all=float(np.logaddexp.reduce([-f["J"] for f in res])), time=time.time() - t0)
    json.dump(out, open(DATA / f"v3_e1_minima_s{S}.json", "w"), indent=1)
    print("minima", out, flush=True)


def part_lis(S, P=40000, seeds=5, chunk=1000, hchunk=100):
    """Laplace importance sampling in noise space: the proposal is the mixture over both instantons of the Gaussians
    N(xi*_l, H_l^{-1}), H_l the full Hessian of the discrete action (the Gaussian dressing itself, used as a sampler),
    with mixture weights from the Laplace estimates; exact weights for the full event g = g_G2 + g_G3.
    Z / Z_Laplace estimates the beyond-Gaussian correction directly.  Saved to ../data/v3_e1_lis_s{S}.json and the
    per-path log weights and G2 responsibilities to ../data/v3_e1_lis_s{S}.npz."""
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); dt = E.dt
    comps = []
    for inst in insts:
        l = inst["l"]; shape = inst["xi"].shape; n = int(np.prod(shape))
        f = lambda z: E._J(z.reshape(shape), l)
        g = jax.grad(f); x0 = jnp.asarray(inst["xi"].ravel())
        hvp = jax.jit(jax.vmap(lambda v: jax.jvp(g, (x0,), (v,))[1]))
        H = np.zeros((n, n)); I = np.eye(n)
        for k in range(0, n, hchunk):
            H[:, k:k + hchunk] = np.asarray(hvp(jnp.asarray(I[k:k + hchunk]))).T
        lam, Q = np.linalg.eigh(0.5 * (H + H.T)); del H, I
        J = float(f(x0)); lap = -J - 0.5 * np.sum(np.log(lam))
        comps.append(dict(l=l, mu=np.asarray(x0), lam=lam, Q=Q, laplace=lap, shape=shape))
        print("hessian", l, "J %.4f laplace %.4f lam_min %.3f" % (J, lap, lam[0]), "%.0fs" % (time.time() - t0), flush=True)
    shape = comps[0]["shape"]; n = int(np.prod(shape))
    lap = np.array([c["laplace"] for c in comps]); logpi = lap - np.logaddexp.reduce(lap)
    lap_total = float(np.logaddexp.reduce(lap))

    def terms(xi):
        path = E._forward(xi.reshape(shape))
        U = jnp.sum(jax.vmap(m.V)(path[:-1], E.ts)) * dt
        return 0.5 * jnp.sum(xi**2) + U, m.logg_list[0](path[-1]), m.logg_list[1](path[-1])
    terms_b = jax.jit(jax.vmap(terms))

    def logq_all(xi):          # log q_l(xi) up to the common (2 pi)^{-n/2}, for both components; xi (B, n)
        out = []
        for c, lp in zip(comps, logpi):
            y = (xi - c["mu"]) @ c["Q"]                      # coordinates in the eigenbasis
            out.append(lp + 0.5 * np.sum(np.log(c["lam"])) - 0.5 * np.sum(y * y * c["lam"], axis=1))
        return np.stack(out, 1)

    rows = []; LW = []; R2 = []
    for sd in range(seeds):
        rng = np.random.default_rng(1000 + sd); lw_all = []; r2_all = []
        for k in range(0, P, chunk):
            B = min(chunk, P - k)
            which = rng.choice(len(comps), size=B, p=np.exp(logpi))
            z = rng.standard_normal((B, n)); xi = np.empty((B, n))
            for ci, c in enumerate(comps):
                sel = which == ci
                if sel.any():
                    xi[sel] = c["mu"] + (z[sel] / np.sqrt(c["lam"])) @ c["Q"].T
            A, lg0, lg1 = map(np.asarray, terms_b(jnp.asarray(xi)))
            lgsum = np.logaddexp(lg0, lg1)
            lw = -A + lgsum - np.logaddexp.reduce(logq_all(xi), axis=1)
            lw_all.append(lw); r2_all.append(np.exp(lg0 - lgsum))
        lw = np.concatenate(lw_all); r2 = np.concatenate(r2_all); LW.append(lw); R2.append(r2)
        mx = lw.max(); w = np.exp(lw - mx); logZ = float(mx + np.log(w.mean()))
        ess = float(w.sum()**2 / (w**2).sum() / len(w)); relerr = float(np.sqrt((w**2).mean() / w.mean()**2 - 1) / np.sqrt(len(w)))
        rows.append(dict(logZ=logZ, ess=ess, relerr=relerr, share_G2=float((w * r2).sum() / w.sum()),
                         correction=logZ - lap_total, maxw_frac=float(w.max() / w.sum())))
        print("lis seed", sd, rows[-1], "%.0fs" % (time.time() - t0), flush=True)
    lz = np.array([r["logZ"] for r in rows]); sh = np.array([r["share_G2"] for r in rows])
    allw = np.concatenate(LW); mx = allw.max(); pooled = float(mx + np.log(np.exp(allw - mx).mean()))
    out = dict(s=S, laplace=lap.tolist(), laplace_total=lap_total, runs=rows, logZ_mean=float(lz.mean()),
               logZ_sd=float(lz.std(ddof=1)), logZ_pooled=pooled, share_G2_mean=float(sh.mean()), share_G2_sd=float(sh.std(ddof=1)),
               ess_mean=float(np.mean([r["ess"] for r in rows])), time=time.time() - t0)
    json.dump(out, open(DATA / f"v3_e1_lis_s{S}.json", "w"), indent=1)
    np.savez_compressed(DATA / f"v3_e1_lis_s{S}.npz", logw=np.stack(LW), resp_G2=np.stack(R2).astype(np.float32))
    print("lis", {k: v for k, v in out.items() if k != "runs"}, flush=True)


def part_tlis(S, P=40000, seeds=5, chunk=1000, hchunk=100, ny=4001):
    """Threshold-aware Gaussian dressing.  The trip indicator g_l = exp(-(1-h_l)_+^2 / (2 w^2)) is a soft half-space
    in the relay heat h_l at T, so the Laplace expansion of log g_l (curvature -1/w^2 at the instanton) is a poor
    model beyond the threshold.  Keep the Gaussian of F - l'h (H_L = H_J - a a^T / w^2, a = grad_xi h_l at xi*), and
    integrate the exact event factor exp(phi(y)), phi(y) = log g(h*+y) - log g(h*) - l' y, along y = a.delta:
        Z_l ~ exp(-J*) det(H_L)^{-1/2} E_{y ~ N(0, sigma^2)}[exp(phi(y))],  sigma^2 = a^T H_L^{-1} a.
    The same model, q_l(delta) = N(delta; 0, H_L^{-1}) exp(phi(a.delta)) / I_l, is sampled exactly (1-D marginal by
    inverse CDF, the rest Gaussian conditional) and used as a mixture proposal with exact weights for g = g_G2 + g_G3.
    Saved to ../data/v3_e1_tlis_s{S}.json and per-path log weights to ../data/v3_e1_tlis_s{S}.npz."""
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); dt = E.dt; w = float(m.wtgt)
    comps = []
    for inst in insts:
        l = inst["l"]; shape = inst["xi"].shape; n = int(np.prod(shape))
        f = lambda z: E._J(z.reshape(shape), l)
        gJ = jax.grad(f); x0 = jnp.asarray(inst["xi"].ravel())
        hvp = jax.jit(jax.vmap(lambda v: jax.jvp(gJ, (x0,), (v,))[1]))
        H = np.zeros((n, n)); I = np.eye(n)
        for k in range(0, n, hchunk):
            H[:, k:k + hchunk] = np.asarray(hvp(jnp.asarray(I[k:k + hchunk]))).T
        lam, Q = np.linalg.eigh(0.5 * (H + H.T)); del H, I
        hfun = lambda z: E._forward(z.reshape(shape))[-1][12 + l]
        hstar = float(hfun(x0)); a = np.asarray(jax.grad(hfun)(x0))
        xT = E._forward(x0.reshape(shape))[-1]
        assert abs(float(m.logg_list[l](xT)) + 0.5 * max(1 - hstar, 0)**2 / w**2) < 1e-8, "event coordinate mismatch"
        J = float(f(x0)); lg_star = -0.5 * max(1 - hstar, 0)**2 / w**2; lp = max(1 - hstar, 0) / w**2   # l' = dlog g/dh
        aQ = Q.T @ a; sJ = float(np.sum(aQ**2 / lam))
        assert hstar < 1 and sJ < w**2, (hstar, sJ, w**2)
        logdetHL = float(np.sum(np.log(lam)) + np.log(1 - sJ / w**2)); sig2 = sJ / (1 - sJ / w**2); sig = np.sqrt(sig2)
        ygrid = np.linspace(-10 * sig, 10 * sig + 2 * (1 - hstar), ny)
        phi = -0.5 * np.maximum(1 - hstar - ygrid, 0)**2 / w**2 - lg_star - lp * ygrid
        logdens = phi - 0.5 * ygrid**2 / sig2 - 0.5 * np.log(2 * np.pi * sig2)
        mx = logdens.max(); dens = np.exp(logdens - mx); dy = ygrid[1] - ygrid[0]
        logI = float(mx + np.log(np.trapezoid(dens, dx=dy)))
        cdf = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * dy)]); cdf /= cdf[-1]
        tlap = -J - 0.5 * logdetHL + logI; lap = -J - 0.5 * float(np.sum(np.log(lam)))
        u = (Q * (1 / lam)) @ aQ                        # H_J^{-1} a
        comps.append(dict(l=l, mu=np.asarray(x0), lam=lam, Q=Q, a=a, u=u, sJ=sJ, sig2=sig2, w=w, hstar=hstar, lp=lp, lg_star=lg_star,
                          logdetHL=logdetHL, logI=logI, ygrid=ygrid, cdf=cdf, tlap=tlap, lap=lap, J=J))
        print("route", l, dict(J=J, hstar=hstar, lp=lp, sJ=sJ, sigma_h=sig, laplace=lap, tlaplace=tlap, logI=logI),
              "%.0fs" % (time.time() - t0), flush=True)
    shape = insts[0]["xi"].shape; n = int(np.prod(shape))
    tl = np.array([c["tlap"] for c in comps]); logpi = tl - np.logaddexp.reduce(tl)
    tl_total = float(np.logaddexp.reduce(tl)); lap_total = float(np.logaddexp.reduce([c["lap"] for c in comps]))
    print("threshold-aware Laplace total %.4f (plain %.4f), G2 share %.3f" % (tl_total, lap_total, np.exp(logpi[0])), flush=True)
    if seeds == 0:                                   # estimate only (part "tlap")
        out = dict(s=S, routes=[{k: c[k] for k in ("l", "J", "hstar", "lp", "sJ", "sig2", "lap", "tlap", "logI")} for c in comps],
                   laplace_total=lap_total, tlaplace_total=tl_total, tlaplace_share_G2=float(np.exp(logpi[0])))
        json.dump(out, open(DATA / f"v3_e1_tlap_s{S}.json", "w"), indent=1); return

    def terms(xi):
        path = E._forward(xi.reshape(shape))
        U = jnp.sum(jax.vmap(m.V)(path[:-1], E.ts)) * dt
        return 0.5 * jnp.sum(xi**2) + U, m.logg_list[0](path[-1]), m.logg_list[1](path[-1])
    terms_b = jax.jit(jax.vmap(terms))

    def phi_of(c, y):
        return -0.5 * np.maximum(1 - c["hstar"] - y, 0)**2 / c["w"]**2 - c["lg_star"] - c["lp"] * y

    def logq_all(xi):
        out = []
        for c, lpi in zip(comps, logpi):
            dl = xi - c["mu"]; yQ = dl @ c["Q"]; y = dl @ c["a"]
            quad = np.sum(yQ * yQ * c["lam"], axis=1) - y**2 / c["w"]**2          # delta^T H_L delta
            out.append(lpi + 0.5 * c["logdetHL"] - 0.5 * quad + phi_of(c, y) - c["logI"])
        return np.stack(out, 1)

    rows = []; LW = []; R2 = []
    for sd in range(seeds):
        rng = np.random.default_rng(2000 + sd); lw_all = []; r2_all = []
        for k in range(0, P, chunk):
            B = min(chunk, P - k)
            which = rng.choice(len(comps), size=B, p=np.exp(logpi)); xi = np.empty((B, n))
            for ci, c in enumerate(comps):
                sel = np.where(which == ci)[0]
                if len(sel) == 0: continue
                z = rng.standard_normal((len(sel), n)); zeta = rng.standard_normal(len(sel))
                d0 = (z / np.sqrt(c["lam"])) @ c["Q"].T + np.outer(zeta / np.sqrt(c["w"]**2 - c["sJ"]), c["u"])   # N(0, H_L^{-1})
                y0 = d0 @ c["a"]
                y = np.interp(rng.random(len(sel)), c["cdf"], c["ygrid"])
                HLa = c["u"] * c["w"]**2 / (c["w"]**2 - c["sJ"])                 # H_L^{-1} a
                xi[sel] = c["mu"] + d0 + np.outer((y - y0) / c["sig2"], HLa)
            A, lg0, lg1 = map(np.asarray, terms_b(jnp.asarray(xi)))
            lgsum = np.logaddexp(lg0, lg1)
            lw_all.append(-A + lgsum - np.logaddexp.reduce(logq_all(xi), axis=1)); r2_all.append(np.exp(lg0 - lgsum))
        lw = np.concatenate(lw_all); r2 = np.concatenate(r2_all); LW.append(lw); R2.append(r2)
        mx = lw.max(); wt = np.exp(lw - mx); logZ = float(mx + np.log(wt.mean()))
        ess = float(wt.sum()**2 / (wt**2).sum() / len(wt)); relerr = float(np.sqrt((wt**2).mean() / wt.mean()**2 - 1) / np.sqrt(len(wt)))
        rows.append(dict(logZ=logZ, ess=ess, relerr=relerr, share_G2=float((wt * r2).sum() / wt.sum()),
                         correction=logZ - tl_total, maxw_frac=float(wt.max() / wt.sum())))
        print("tlis seed", sd, rows[-1], "%.0fs" % (time.time() - t0), flush=True)
    lz = np.array([r["logZ"] for r in rows]); sh = np.array([r["share_G2"] for r in rows])
    allw = np.concatenate(LW); mx = allw.max(); pooled = float(mx + np.log(np.exp(allw - mx).mean()))
    out = dict(s=S, routes=[{k: c[k] for k in ("l", "J", "hstar", "lp", "sJ", "sig2", "lap", "tlap", "logI")} for c in comps],
               laplace_total=lap_total, tlaplace_total=tl_total, tlaplace_share_G2=float(np.exp(logpi[0])), runs=rows,
               logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), logZ_pooled=pooled, share_G2_mean=float(sh.mean()),
               share_G2_sd=float(sh.std(ddof=1)), ess_mean=float(np.mean([r["ess"] for r in rows])), time=time.time() - t0)
    json.dump(out, open(DATA / f"v3_e1_tlis_s{S}.json", "w"), indent=1)
    np.savez_compressed(DATA / f"v3_e1_tlis_s{S}.npz", logw=np.stack(LW), resp_G2=np.stack(R2).astype(np.float32))
    print("tlis", {k: v for k, v in out.items() if k not in ("runs",)}, flush=True)


def part_soft(S, nmodes=3, ntau=13, span=4.0, hchunk=100):
    """Anharmonicity of the softest Hessian modes of the discrete action at each instanton.  For the nmodes softest
    eigenvectors v_k: the straight profile J(xi* + tau v_k) - J*, against (1/2) lam_k tau^2, for tau up to +-span
    standard deviations; for the softest mode also the relaxed profile (J minimized over the orthogonal complement at
    fixed tau), and the one-mode collective-coordinate correction to the Laplace estimate,
        log[ int dtau exp(-(J_relaxed(tau) - J*)) / sqrt(2 pi / lam_1) ],
    with the transverse determinant kept at its instanton value.  Saved to ../data/v3_e1_soft_s{S}.json."""
    from scipy.optimize import minimize
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); out = dict(s=S, routes=[])
    for inst in insts:
        l = inst["l"]; shape = inst["xi"].shape; n = int(np.prod(shape))
        f = lambda z: E._J(z.reshape(shape), l)
        gJ = jax.grad(f); x0 = jnp.asarray(inst["xi"].ravel()); J0 = float(f(x0))
        hvp = jax.jit(jax.vmap(lambda v: jax.jvp(gJ, (x0,), (v,))[1]))
        H = np.zeros((n, n)); I = np.eye(n)
        for k in range(0, n, hchunk):
            H[:, k:k + hchunk] = np.asarray(hvp(jnp.asarray(I[k:k + hchunk]))).T
        lam, Q = np.linalg.eigh(0.5 * (H + H.T)); del H, I
        fb = jax.jit(jax.vmap(f)); vg = jax.jit(jax.value_and_grad(f))
        r = dict(l=l, J=J0, lam=lam[:nmodes].tolist(), straight=[])
        for k in range(nmodes):
            sd = 1 / np.sqrt(lam[k]); taus = np.linspace(-span, span, ntau) * sd
            Js = np.asarray(fb(jnp.asarray(np.asarray(x0)[None] + taus[:, None] * Q[:, k][None]))) - J0
            r["straight"].append(dict(tau=taus.tolist(), dJ=Js.tolist(), quad=(0.5 * lam[k] * taus**2).tolist()))
        v = Q[:, 0]; sd = 1 / np.sqrt(lam[0]); taus = np.linspace(-span, span, ntau) * sd; rel = []
        eta = np.zeros(n)
        for tau in taus:
            def obj(e):
                e = e - v * (v @ e); z = np.asarray(x0) + tau * v + e
                val, gr = vg(jnp.asarray(z)); gr = np.asarray(gr); return float(val), gr - v * (v @ gr)
            res = minimize(obj, np.zeros(n), jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
            rel.append(float(res.fun) - J0)
        rel = np.array(rel); dt_ = taus[1] - taus[0]
        corr = float(np.log(np.sum(np.exp(-rel)) * dt_) - 0.5 * np.log(2 * np.pi / lam[0]))
        corr_straight = float(np.log(np.sum(np.exp(-np.array(r["straight"][0]["dJ"]))) * dt_) - 0.5 * np.log(2 * np.pi / lam[0]))
        r.update(relaxed=dict(tau=taus.tolist(), dJ=rel.tolist()), coll_corr=corr, coll_corr_straight=corr_straight)
        out["routes"].append(r)
        print("route", l, "lam", np.round(lam[:nmodes], 3), "relaxed dJ", np.round(rel, 3), "quad", np.round(0.5 * lam[0] * taus**2, 3),
              "corr %.3f (straight %.3f)" % (corr, corr_straight), "%.0fs" % (time.time() - t0), flush=True)
        for k in range(nmodes):
            print("   straight mode", k, np.round(r["straight"][k]["dJ"], 3), flush=True)
    json.dump(out, open(DATA / f"v3_e1_soft_s{S}.json", "w"), indent=1)


def part_family(S, hs=(0.85, 0.9, 0.94, 0.97, 1.0, 1.03, 1.06, 1.1, 1.15, 1.2, 1.3, 1.4), w0=0.005):
    """Dressed instanton family along the event coordinate.  For each route l and each relay-heat level h' the
    instanton of F(xi) + (h_l(T) - h')^2 / (2 w0^2) (a narrow window) and its Laplace estimate (corrected discrete
    Riccati recursion) give the density of h_l(T) under the unnormalized fused law,
        p_l(h') ~ Z_window(h') / (sqrt(2 pi) w0).
    The trip is then priced by the exact one-dimensional integral Z_l = int g_l(h) p_l(h) dh (log p_l interpolated by
    a cubic spline), so the fluctuation prefactor is allowed to change along the event coordinate.
    Saved to ../data/v3_e1_family_s{S}.json."""
    from scipy.interpolate import CubicSpline
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); w = float(m.wtgt); lg_orig = list(m.logg_list)
    out = dict(s=S, w0=w0, routes=[])
    for inst in insts:
        l = inst["l"]; xi_prev = np.asarray(inst["xi"]); rows = []
        order = np.argsort(np.abs(np.array(hs) - 1.0))                 # start near the threshold, walk outward
        res = {}
        for j in order:
            hp = float(hs[j])
            m.logg_list = list(lg_orig); m.logg_list[l] = (lambda hp_: (lambda x: -0.5 * ((x[12 + l] - hp_) / w0)**2))(hp)
            E._vg = {}
            near = min(res.keys(), key=lambda k: abs(k - hp)) if res else None
            st = res[near]["xi"] if near is not None else xi_prev
            ins = E.instanton(st, l, maxiter=6000); ins["l"] = l
            tb = E.riccati_d(ins); lz = float(tb["logZ_laplace"])
            hT = float(ins["path"][-1][12 + l])
            res[hp] = dict(xi=ins["xi"], J=float(ins["J"]), hT=hT, logZw=lz, logp=lz - np.log(np.sqrt(2 * np.pi) * w0))
            print("route", l, "h' %.3f hT %.4f J %.4f logp %.4f" % (hp, hT, ins["J"], res[hp]["logp"]), "%.0fs" % (time.time() - t0), flush=True)
        m.logg_list = list(lg_orig)
        hh = np.array(sorted(res)); lp = np.array([res[h]["logp"] for h in hh]); sp = CubicSpline(hh, lp)
        grid = np.linspace(hh[0], hh[-1], 20001); lg = -0.5 * np.maximum(1 - grid, 0)**2 / w**2
        f_ = lg + sp(grid); mx = f_.max(); logZl = float(mx + np.log(np.trapezoid(np.exp(f_ - mx), grid)))
        # mass outside the grid: below, g is < exp(-0.5 (0.15/0.05)^2); above, extrapolate the last slope
        slope = (lp[-1] - lp[-2]) / (hh[-1] - hh[-2]); tail_hi = lp[-1] - np.log(-slope) if slope < 0 else np.inf
        rows = [dict(h=float(h), hT=res[h]["hT"], J=res[h]["J"], logp=res[h]["logp"]) for h in hh]
        out["routes"].append(dict(l=l, rows=rows, logZ=logZl, logZ_tail_above=float(tail_hi)))
        print("route", l, "family logZ %.4f (tail above grid %.2f)" % (logZl, tail_hi), flush=True)
    lz = [r["logZ"] for r in out["routes"]]
    out.update(logZ_total=float(np.logaddexp.reduce(lz)), share_G2=float(1 / (1 + np.exp(lz[1] - lz[0]))))
    json.dump(out, open(DATA / f"v3_e1_family_s{S}.json", "w"), indent=1)
    print("family", dict(s=S, logZ_total=out["logZ_total"], share_G2=out["share_G2"]), flush=True)


def part_smc(S, P=40000, seeds=5, ess_frac=0.5):
    """Guided and twisted Feynman-Kac SMC for E1.  Proposal: the discrete-optimal mean shift of the or-mixture of
    tilted Riccati tubes (corrected recursion), as in the tube guide.  Twist: psi_n(x) = log sum_l h~_{l,n}(x), the
    tubes' quadratic log-backward functions.  Incremental weight: Girsanov term - V dt + psi_{n+1} - psi_n; systematic
    resampling when ESS < ess_frac P; final factor log g - psi_N.  Unbiased for Z_(1,1)[g]; the resampling stops the
    weight degeneracy that accumulates over 1000 steps in a single importance-sampling pass.
    Saved to ../data/v3_e1_smc_s{S}.json."""
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); dt, N = E.dt, m.N
    tubes = [E.riccati_d(i, tilt=True) for i in insts]
    TP = jnp.asarray(np.stack([t["path"] for t in tubes])); TPp = jnp.asarray(np.stack([t["p"] for t in tubes]))
    TA = np.stack([t["A"] for t in tubes]); w_, V_ = np.linalg.eigh(TA)
    TA = jnp.asarray(np.einsum("lnij,lnj,lnkj->lnik", V_, np.maximum(w_, 0), V_)); TC = jnp.asarray(np.stack([t["c"] for t in tubes]))
    I = jnp.eye(m.d); lse = jax.scipy.special.logsumexp

    def psi(x, n):                                   # twist: log of the or-mixture of tube quadratics at step n
        dx = x[None] - TP[:, n]
        return lse(TC[:, n] + jnp.einsum("ld,ld->l", TPp[:, n], dx) - 0.5 * jnp.einsum("ld,lde,le->l", dx, TA[:, n], dx))

    def shift(x, n):                                 # discrete-optimal mean shift under the or-mixture (tube guide)
        t = n * dt; Sg = m.sigma(x); b = m.drift(x, t); Sig = Sg @ Sg.T * dt
        mm = x + b * dt - TP[:, n + 1]
        def comp(A, p, c, mv):
            Gm = jnp.linalg.solve(I + A @ Sig, I); pp = Gm @ p; Ap = Gm @ A
            K = c + 0.5 * p @ Gm.T @ Sig @ p - 0.5 * jnp.linalg.slogdet(I + Sig @ A)[1]
            return K + pp @ mv - 0.5 * mv @ Ap @ mv, pp - Ap @ mv
        ps, q = jax.vmap(comp)(TA[:, n + 1], TPp[:, n + 1], TC[:, n + 1], mm)
        return Sg.T @ (jax.nn.softmax(ps) @ q), b, Sg

    def prop(x, n, z):
        v, b, Sg = shift(x, n)
        xn = x + (b + Sg @ v) * dt + Sg @ z * jnp.sqrt(dt)
        inc = -v @ z * jnp.sqrt(dt) - 0.5 * v @ v * dt - m.V(x, n * dt) * dt + psi(xn, n + 1) - psi(x, n)
        return xn, inc
    propb = jax.vmap(prop, (0, None, 0))
    lgT = jax.vmap(lambda x: lse(jnp.array([lg(x) for lg in m.logg_list])))
    lgc = jax.vmap(lambda x: jnp.array([lg(x) for lg in m.logg_list]))
    psiT = jax.vmap(lambda x: psi(x, N))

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
    run = jax.jit(lambda key: jax.lax.scan(step, (jnp.tile(m.x0[None], (P, 1)), jnp.zeros(P), 0.0, key, 0), jnp.arange(N)))
    rows = []
    for sd in range(seeds):
        (XT, lw, logZ, _, nres), esss = run(jax.random.PRNGKey(3000 + sd))
        lwf = lw + lgT(XT) - psiT(XT); w = np.exp(np.asarray(lwf - lwf.max()))
        lz = float(logZ + lse(lwf) - jnp.log(P) + psi(m.x0, 0))
        r2 = np.exp(np.asarray(lgc(XT)[:, 0] - lgT(XT)))
        rows.append(dict(logZ=lz, n_resample=int(nres), final_ess=float(w.sum()**2 / (w**2).sum() / P),
                         min_step_ess=float(np.min(np.asarray(esss))), share_G2=float((w * r2).sum() / w.sum()), time=time.time() - t0))
        print("smc seed", sd, rows[-1], flush=True)
    lz = np.array([r["logZ"] for r in rows]); sh = np.array([r["share_G2"] for r in rows])
    out = dict(s=S, P=P, runs=rows, logZ_mean=float(lz.mean()), logZ_sd=float(lz.std(ddof=1)), share_G2_mean=float(sh.mean()),
               share_G2_sd=float(sh.std(ddof=1)), n_resample_mean=float(np.mean([r["n_resample"] for r in rows])))
    json.dump(out, open(DATA / f"v3_e1_smc_s{S}.json", "w"), indent=1)
    print("smc", {k: v for k, v in out.items() if k != "runs"}, flush=True)


def part_cmc(S, P=40000, ns=(500, 700, 800, 900, 950)):
    t0 = time.time(); d, insts = load_insts(S)
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m); dt = m.T / m.N; res = {}
    d["c_gauss"] = [E.riccati_d(i)["c"] for i in insts]          # v3: recomputed with the corrected recursion
    drift = jax.vmap(m.drift, (0, None)); Vf = jax.vmap(m.V, (0, None)); Sg = m.S

    def run(x_start, n0, l, key):
        def step(carry, n):
            X, lw, k = carry; k, k1 = jax.random.split(k)
            z = jax.random.normal(k1, (P, m.m))
            lw = lw - Vf(X, n * dt) * dt
            X = X + drift(X, n * dt) * dt + z @ Sg.T * jnp.sqrt(dt)
            return (X, lw, k), None
        X0 = jnp.tile(jnp.asarray(x_start)[None], (P, 1))
        (XT, lw, _), _ = jax.lax.scan(step, (X0, jnp.zeros(P), key), jnp.arange(n0, m.N))
        return lw + jax.vmap(m.logg_list[l])(XT)

    for inst in insts:
        l = inst["l"]; rows = []
        for n0 in ns:
            lw = np.asarray(jax.jit(run, static_argnums=(1, 2))(inst["path"][n0], n0, l, jax.random.PRNGKey(n0 + 17 * l)))
            z, re, ess = lse_mean(lw)
            rows.append(dict(n=n0, t=n0 * dt, logh_mc=z, relerr=re, ess=ess, c_riccati=float(d["c_gauss"][l][n0])))
            print(["G2", "G3"][l], rows[-1], "%.0fs" % (time.time() - t0), flush=True)
        res[["G2", "G3"][l]] = rows
    json.dump(res, open(DATA / f"v3_e1_cmc_s{S}.json", "w"), indent=1)


def part_znorm(S):
    """Normalization Z_beta[1] = E_Q[e^{-int V}] by adaptive (cross-entropy) refinement from the nominal process
    (no terminal event), final control with five seeds; for noise levels where brute force is too noisy."""
    t0 = time.time()
    m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); m.logg_list = [lambda x: jnp.zeros(())]
    hist, ctrl = D.ce_refine(m, jax.random.PRNGKey(9), P=30000, iters=6, window=50, affine_from=1, monotone=True)
    fin = []
    for sd in range(5):
        lw, comps, _ = D.ce_paths(m, jax.random.PRNGKey(900 + sd), ctrl, P=20000, nrec=1)
        st = D.stats(lw, comps); fin.append(dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"]))
        print("  Znorm CE final seed", sd, fin[-1], flush=True)
    out = dict(s=S, ce_hist=[dict(logZ=h["logZ"], ess=h["ess"], relerr=h["relerr"]) for h in hist], final=fin, time=time.time() - t0)
    json.dump(out, open(DATA / f"v3_e1_znorm_s{S}.json", "w"), indent=1); print("znorm done %.0fs" % out["time"], flush=True)


if __name__ == "__main__":
    part, S = sys.argv[1], float(sys.argv[2])
    dict(core=part_core, hess=part_hess, cmc=part_cmc, znorm=part_znorm, prep1=part_prep1, laplace=part_laplace, tubes2=part_tubes2, ce2=part_ce2, route=part_route, minima=part_minima, lis=part_lis, tlis=part_tlis, soft=part_soft, family=part_family, smc=part_smc,
         tlap=lambda S_: part_tlis(S_, seeds=0))[part](S)
