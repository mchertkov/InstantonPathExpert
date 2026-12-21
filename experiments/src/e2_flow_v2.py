"""E2 (revised): rare capture of a tracer in the attached eddies behind a cylinder, under a two-camera composition.
Usage: python e2_flow_v2.py s b blo tag      (writes ../data/e2v2_<tag>.pkl)"""
from common import DATA
import numpy as np, jax, jax.numpy as jnp, time, sys, pickle
import flow2 as F, dressing as D
from inst_search import waypath, ROUTES
SEL = {(0, "over"): "over-sep", (0, "under"): "under-clos", (1, "under"): "under-sep", (1, "over"): "over-clos"}

def run(s, b, blo, tag, Np=40000, nrec=400):
    t0 = time.time()
    m = F.Flow(s=s, b=b, blo=blo, target="bump"); E = D.Engine(m)
    out = dict(s=s, b=b, blo=blo, inst={}, tubes={})
    tubes = []
    for (l, side), rname in SEL.items():
        wps, fr = ROUTES[rname]; tgt = m.cu if l == 0 else m.cl
        inst = E.instanton_path(waypath(m, wps + [tuple(tgt)], fr), l)
        p = inst["path"]; i = np.argmin(np.abs(p[:, 0])); found = "over" if p[i, 1] > 0 else "under"
        tb = E.riccati(inst); tb["key"] = (l, side); tubes.append(tb)
        out["inst"][(l, side)] = dict(J=inst["J"], laplace=tb["logZ_laplace"], path=p, found_side=found,
                                     parts=E.action_parts(inst), nit=inst["nit"])
        print(tag, (l, side), found, "J=%.3f lap=%.3f" % (inst["J"], tb["logZ_laplace"]), flush=True)
    out["laplace_total"] = float(np.logaddexp.reduce([t["logZ_laplace"] for t in tubes]))
    F.set_grid(480 if s >= 0.6 else 640); hs, _ = F.oracle(m, m.logg_list, nt=3 * m.N, store=3 if s >= 0.6 else 6)
    z = [F.interp_polar(h[0], np.array([np.asarray(m.x0)]))[0] for h in hs]
    out["oracle"] = dict(logZ=float(np.log(sum(z))), share_up=float(z[0] / sum(z)))
    print(tag, "oracle", out["oracle"], "laplace %.3f" % out["laplace_total"], flush=True)
    gd = F.doob_guide(hs, m.N)
    for mode in ("nominal", "tubes", "doob"):
        t1 = time.time()
        lw, xT, comps, _ = E.sample(Np, jax.random.PRNGKey(7), tubes=tubes if mode == "tubes" else (), mode=mode, doob=gd)
        st = D.stats(lw, comps); st["shares"] = st["shares"].tolist(); st["time"] = time.time() - t1; out[mode] = st
        print(tag, mode, "logZ %.3f relerr %.3f ess %.4f shares %s" % (st["logZ"], st["relerr"], st["ess"], np.round(st["shares"], 3)), flush=True)
    # adaptive (cross-entropy) Gaussian dressing: from the composed SDE itself, and from the discrete instanton tubes
    if CE:
        dtubes = []
        for (l, side), rname in SEL.items():
            pass
        for mode, init in (("ce_nominal", None), ("ce_tubes", "tubes")):
            ctrl0 = None
            if init == "tubes":
                ins = [dict(xi=None, path=out["inst"][k]["path"], l=k[0]) for k in SEL]
                ctrl0 = D.tube_ctrl(m, [E.riccati_d(i) for i in ins])
            hist, _ = D.ce_refine(m, jax.random.PRNGKey(21), P=20000, iters=5, window=25, init=ctrl0)
            out[mode] = [dict(logZ=h["logZ"], ess=h["ess"], relerr=h["relerr"], shares=np.asarray(h["shares"]).tolist()) for h in hist]
            print(tag, mode, "final ess %.4f logZ %.3f" % (hist[-1]["ess"], hist[-1]["logZ"]), flush=True)
    # a few target-distributed paths (Doob-guided, resampled by weight) for the figure
    lw, xT, comps, rec = E.sample(4000, jax.random.PRNGKey(9), mode="doob", doob=gd, record=lambda x: x)
    w = np.exp(lw - lw.max()); w /= w.sum(); idx = np.random.default_rng(0).choice(len(w), nrec, p=w)
    out["paths"] = rec[idx][:, ::4].astype(np.float32)
    out["time"] = time.time() - t0
    pickle.dump(out, open(DATA / f"e2v2_{tag}.pkl", "wb"))
    print(tag, "done %.0fs" % out["time"], flush=True)

CE = True
if __name__ == "__main__":
    s, b = float(sys.argv[1]), float(sys.argv[2]); blo = float(sys.argv[3]); tag = sys.argv[4]
    run(s, b, blo, tag)
