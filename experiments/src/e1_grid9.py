"""E1 (revised): WSCC 9-bus after an AI-training burst; droop-retune and GSU-limiter experts; rare transformer trips."""
from common import DATA
import numpy as np, jax, jax.numpy as jnp, time, pickle, sys
import grid9 as G, dressing as D
S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
P_NOM = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
DK, KF = 0.1, 0.01
out = dict(s=S, dk=DK, kf=KF); t0 = time.time()
def nominal(m, Np, seed):
    E = D.Engine(m); lws, cs = [], []
    for b in range(max(1, Np // 100000)):
        lw, xT, c, _ = E.sample(min(Np, 100000), jax.random.PRNGKey(seed + b), mode="nominal"); lws.append(lw); cs.append(c)
    st = D.stats(np.concatenate(lws), np.concatenate(cs)); st["shares"] = st["shares"].tolist(); return st
# --- rarity of the composed event relative to the reference and to each expert
for lab, dk, kf, beta, Np in (("R", 0, 0, (1, 1), 100000), ("P1", DK, 0, (1, 0), 100000), ("P2", 0, KF, (0, 1), 100000), ("Pstar", DK, KF, (1, 1), P_NOM)):
    st = nominal(G.Grid9(dk=dk, kf=kf, beta=beta, s=S), Np, 11); out[lab] = st
    print(lab, "logP %.3f relerr %.3f ess %.4f shares %s  %.0fs" % (st["logZ"], st["relerr"], st["ess"], np.round(st["shares"], 3), time.time() - t0), flush=True)
m = G.Grid9(dk=DK, kf=KF, beta=(1, 1), s=S); E = D.Engine(m)
# --- instantons: one per transformer (G2, G3), several initial guesses each
insts = []
for l in (0, 1):
    best = None
    for init in range(3):
        xi0 = np.zeros((m.N, 6))
        if init == 0: xi0[:, 5] = 0.3
        if init == 1: xi0[:300, 1 + l] = -1.0
        if init == 2: xi0[:300, 3 + l] = 1.0
        inst = E.instanton(xi0, l, maxiter=5000)
        if best is None or inst["J"] < best["J"]: best = inst
    insts.append(best)
    print("route G%d  J=%.3f  channel energies %s" % (l + 2, best["J"], np.round(0.5 * (best["xi"]**2).sum(0), 2)), flush=True)
out["inst"] = [dict(J=i["J"], xi=i["xi"], path=i["path"], parts=E.action_parts(i)) for i in insts]
tubes_g = [E.riccati_d(i) for i in insts]; tubes_t = [E.riccati_d(i, tilt=True) for i in insts]
out["laplace"] = [t["logZ_laplace"] for t in tubes_g]
out["laplace_total"] = float(np.logaddexp(*out["laplace"]))
print("Laplace per route", np.round(out["laplace"], 3), "total %.3f" % out["laplace_total"], flush=True)
for lab, tb in (("tubes", tubes_t),):
    lw, xT, c, _ = E.sample(40000, jax.random.PRNGKey(3), tubes=tb, mode="dtubes")
    st = D.stats(lw, c); st["shares"] = st["shares"].tolist(); out[lab] = st
    print(lab, "logP %.3f relerr %.3f ess %.4f" % (st["logZ"], st["relerr"], st["ess"]), flush=True)
hist, ctrl = D.ce_refine(m, jax.random.PRNGKey(5), P=20000, iters=7, window=25)
out["ce_nominal"] = [dict(logZ=h["logZ"], ess=h["ess"], relerr=h["relerr"], shares=np.asarray(h["shares"]).tolist()) for h in hist]
lw, comps, rec = D.ce_paths(m, jax.random.PRNGKey(77), ctrl, P=20000, nrec=400)
st = D.stats(lw, comps); out["ce_final"] = dict(logZ=st["logZ"], ess=st["ess"], relerr=st["relerr"], shares=st["shares"].tolist())
w = np.exp(lw[:400] - lw[:400].max()); out["ce_rec"] = dict(paths=rec[:, ::5].astype(np.float32), w=w, comps=comps[:400])
print("CE final logP %.3f relerr %.3f ess %.4f shares %s" % (st["logZ"], st["relerr"], st["ess"], np.round(st["shares"], 3)), flush=True)
# deterministic burst response (no noise) for the figure
x = m.x0; dt = m.T / m.N; f = jax.jit(m.drift); det = [np.asarray(x)]
for n in range(m.N): x = x + f(x) * dt; det.append(np.asarray(x))
out["det"] = np.array(det); out["rate"] = np.asarray(m.rate); out["time"] = time.time() - t0
pickle.dump(out, open(DATA / f"e1g9_s{S}.pkl", "wb")); print("done %.0fs" % out["time"])
