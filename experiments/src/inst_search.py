import numpy as np, time, jax, jax.numpy as jnp, pickle, sys
import flow2 as F, dressing as D
def waypath(m, wps, fr):
    t = np.linspace(0, 1, m.N + 1); pts = np.array([np.asarray(m.x0)] + wps)
    return np.stack([np.interp(t, fr, pts[:, k]) for k in range(2)], 1)
ROUTES = {  # side, entry : waypoints and time fractions
 "over-sep":   ([(0, 1.5), (1.2, 1.25)], [0, .25, .45, 1.0]),
 "over-clos":  ([(0, 1.5), (2.97, 0.15)], [0, .25, .5, 1.0]),
 "under-sep":  ([(0, -1.5), (1.2, -1.25)], [0, .25, .45, 1.0]),
 "under-clos": ([(0, -1.5), (2.97, -0.15)], [0, .25, .5, 1.0]),
}
def search(m, verbose=True):
    E = D.Engine(m); out = {}; t0 = time.time()
    for l, tgt in ((0, F.VUP), (1, F.VLO)):
        for name, (wps, fr) in ROUTES.items():
            p0 = waypath(m, wps + [tuple(tgt)], fr + [])  if False else waypath(m, wps + [tuple(tgt)], fr)
            inst = E.instanton_path(p0, l)
            p = inst["path"]; i = np.argmin(np.abs(p[:, 0])); side = "over" if p[i, 1] > 0 else "under"
            inst["route"] = name; inst["side"] = side
            # where did it enter: max |y| after x>1  vs passing near closure
            out[(l, name)] = inst
            if verbose: print(l, name, "J=%.4f" % inst["J"], side, "end", np.round(p[-1], 3), "nit", inst["nit"], inst["msg"][:30], "%.0fs" % (time.time() - t0), flush=True)
    return E, out
if __name__ == "__main__":
    b = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    import os; m = F.Flow(b=b, s=s, target=os.environ.get("TARGET", "bump")); E, out = search(m)
    pickle.dump(out, open(f"/tmp/inst_{m.target}_b{b}_s{s}.pkl", "wb"))
