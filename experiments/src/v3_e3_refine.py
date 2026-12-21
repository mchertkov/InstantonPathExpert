"""v3 check for E3: the interaction factorization h = H / (h1 h2) at lambda = 3.

v2 reports h(0, x0) = 0.0600 from a direct solve of the composed backward equation (relative to the additive-expert
process, with the mismatch potential) against H/(h1 h2) = 0.0572, and attributes the 5% gap to the expert drifts
being frozen over STORE = 5 Crank-Nicolson steps.  Here the coefficient-update interval is refined (STORE = 5, 2, 1
at NT = 1500), everything else as in e3_mol.py.

Usage (from experiments/src):  python v3_e3_refine.py [time|space]
    -> ../data/v3_e3_refine.json (time) or ../data/v3_e3_refine_space.json (grid spacing 0.04, 0.02, 0.01)
"""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from common import DATA
import e3_mol as E3

LAM = 3.0


def set_space(h):
    """Grid spacing for all solves (v2: 0.02)."""
    E3.H_ = h
    E3.SG = np.arange(E3.SLO, E3.SHI + 1e-9, h); E3.QG = np.arange(E3.QLO, E3.QHI + 1e-9, h)


def check(store, nt=1500):
    E3.NT, E3.STORE = nt, store; E3.DTP = E3.T / nt
    h1, h2 = E3.experts()
    A, S, Qm = E3.coupled_ops(LAM)
    Hl = E3.backward(A, (E3.g1(S) * E3.g2(Qm)).ravel(), A.shape[0]).reshape(-1, len(E3.SG), len(E3.QG))
    Sg, Qg = np.meshgrid(E3.SG, E3.QG, indexing="ij")
    l1g = np.log(np.maximum(h1, 1e-300)); l2g = np.log(np.maximum(h2, 1e-300))
    h = np.ones(Sg.size)
    for j in range(h1.shape[0] - 1, 0, -1):          # identical to e3_mol.main, with the chosen STORE
        u1 = 2 * E3.DS_ * np.gradient(0.5 * (l1g[j] + l1g[j - 1]), E3.H_)[:, None] * np.ones_like(Qg)
        u2 = 2 * E3.DQ_ * np.gradient(0.5 * (l2g[j] + l2g[j - 1]), E3.H_)[None, :] * np.ones_like(Sg)
        Vm = 0.5 * (u1 * E3.dWs(Sg, Qg, LAM) + u2 * E3.dWq(Sg, Qg, LAM))
        Aj, _, _ = E3.coupled_ops(LAM, extra=(u1, u2)); Aj = (Aj - diags(Vm.ravel())).tocsc()
        n_ = Aj.shape[0]; lu = splu((identity(n_) - 0.5 * E3.DTP * Aj).tocsc()); Bm = (identity(n_) + 0.5 * E3.DTP * Aj).tocsr()
        for _ in range(store): h = lu.solve(Bm @ h)
    ratio = Hl[0] / (h1[0][:, None] * h2[0][None, :]); hh = h.reshape(Sg.shape)
    region = Hl[0] > 1e-6 * Hl[0].max()
    x0s, x0q = np.array([E3.X0[0]]), np.array([E3.X0[1]])
    return dict(NT=nt, STORE=store, coeff_dt=store * E3.T / nt,
                direct=float(E3.interp2(hh, x0s, x0q)[0]), ratio=float(E3.interp2(ratio, x0s, x0q)[0]),
                maxrel_region=float(np.max(np.abs(hh[region] / ratio[region] - 1))))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "time"
    res = []; t0 = time.time()
    if mode == "time":        # coefficient-update interval (grid spacing 0.02)
        runs = [(0.02, st) for st in (5, 2, 1)]
    else:                     # grid spacing (coefficients updated every 5 steps; the time test shows this does not matter)
        runs = [(h, 5) for h in (0.04, 0.02, 0.01)]
    for h, st in runs:
        set_space(h); r = check(st); r["H"] = h
        r["rel_gap_x0"] = r["direct"] / r["ratio"] - 1; r["time_s"] = time.time() - t0; res.append(r)
        print(r, flush=True)
    json.dump(res, open(DATA / ("v3_e3_refine.json" if mode == "time" else "v3_e3_refine_space.json"), "w"), indent=1)
    print("done %.0fs" % (time.time() - t0))
