"""Independent replications (different seeds) of the sampler comparisons in E1 and E2.
Deterministic parts (instantons, Riccati tubes, oracle) are recomputed once; only the Monte Carlo is repeated."""
import numpy as np, jax, pickle, time, sys
import flow2 as F, grid9 as G, dressing as D
from common import DATA
SEEDS = [101, 202, 303, 404, 505]
def st(lw, c):
    s = D.stats(lw, c); return dict(logZ=s["logZ"], ess=s["ess"], relerr=s["relerr"], share0=float(s["shares"][0]))
which = sys.argv[1] if len(sys.argv) > 1 else "both"
out = {}
if which in ("flow", "both"):
    for s in (1.0, 0.8, 0.6, 0.45):
        t0 = time.time(); run = pickle.load(open(DATA / f"e2v2_s{s}.pkl", "rb"))
        m = F.Flow(s=s, b=0.0, blo=0.0, target="bump"); E = D.Engine(m)
        tubes = [E.riccati(dict(path=v["path"], l=k[0])) for k, v in run["inst"].items()]
        F.set_grid(480 if s >= 0.6 else 640); hs, _ = F.oracle(m, m.logg_list, nt=3 * m.N, store=3 if s >= 0.6 else 6)
        gd = F.doob_guide(hs, m.N); res = {k: [] for k in ("nominal", "tubes", "doob")}
        for sd in SEEDS:
            for mode in res:
                lw, xT, c, _ = E.sample(40000, jax.random.PRNGKey(sd), tubes=tubes if mode == "tubes" else (), mode=mode, doob=gd)
                res[mode].append(st(lw, c))
        out[("flow", s)] = res; del hs
        print("flow s=%.2f" % s, {k: (np.mean([r["ess"] for r in v]), np.std([r["ess"] for r in v]), np.mean([r["logZ"] for r in v]), np.std([r["logZ"] for r in v])) for k, v in res.items()}, "%.0fs" % (time.time() - t0), flush=True)
        pickle.dump(out, open(DATA / f"replications_{which}.pkl", "wb"))
if which in ("grid", "both"):
    t0 = time.time(); run = pickle.load(open(DATA / "e1g9_s1.0.pkl", "rb"))
    m = G.Grid9(dk=run["dk"], kf=run["kf"], beta=(1, 1)); E = D.Engine(m)
    tubes = [E.riccati_d(dict(xi=i["xi"], path=i["path"], l=l), tilt=True) for l, i in enumerate(run["inst"])]
    res = {"nominal": [], "tubes": []}
    for sd in SEEDS:
        lw, xT, c, _ = E.sample(100000, jax.random.PRNGKey(sd), mode="nominal"); res["nominal"].append(st(lw, c))
        lw, xT, c, _ = E.sample(40000, jax.random.PRNGKey(sd), tubes=tubes, mode="dtubes"); res["tubes"].append(st(lw, c))
        print("grid seed", sd, res["nominal"][-1], res["tubes"][-1], "%.0fs" % (time.time() - t0), flush=True)
    out[("grid", 1.0)] = res
    pickle.dump(out, open(DATA / f"replications_{which}.pkl", "wb"))
print("done")
