"""Figure for the revised E1 (nine-bus) experiment."""
import numpy as np, pickle
from common import *
import grid9 as G
d = pickle.load(open(DATA / "e1g9_s1.0.pkl", "rb"))
m = G.Grid9(dk=d["dk"], kf=d["kf"], beta=(1, 1)); T, N = m.T, m.N; t = np.linspace(0, T, N + 1)
rate = np.asarray(d["rate"])
def flows(path):  # GSU flows of G2, G3 along a path (array of states)
    ang = path[:, :3] - path[:, 6:12][:, [G.IB[b] for b in G.GEN_BUS]]
    return (G.E * G.BG * np.sin(ang))[:, 1:] / rate[1:]
# Shows: E1 nine-bus grid: (a) GSU loading on tripping paths; (b) trip probability by transformer under five laws; (c) instanton forcing; (d) sampler ESS: one-shot guides near 1e-3, twisted SMC near 0.18.
# Methods:
# 1. Cached v2 run (e1g9_s1.0.pkl): reference, each expert and the composed SDE, 1e5-4e5 paths with exact weights.
# 2. v3 (v3_e1_checks.json): 4e5 further composed-SDE paths give the deployed-law trip probability (unweighted) and
#    the normalization E[exp(-int V)], so the fused-law probability is the weighted mean divided by it.
# 3. Bars split by transformer with the route shares of each law; fused-law shares from the cached composed run.
# 4. (c) noise of the two instantons (L-BFGS); (d) ESS/N of adaptive affine dressing per round, nominal and tube guides as lines.
# 5. v3: the tube guide and the refinement started from it use the corrected discrete Riccati recursion (constant term
#    p^T G^T Sigma p): tube line = mean ESS/N over five seeds (v3_e1_tubes2_s1.0.json), refinement = v3_e1_ce2_s1.0.json.
# 6. v3: (d) also shows the final ESS/N of guided and twisted SMC (v3_e1_smc_s1.0.json, mean of five seeds).
# Changed: (d) adds the SMC line; tube line from the corrected recursion.
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9)); plt.subplots_adjust(hspace=0.5, wspace=0.32)
# (a) loading along target-distributed paths, coloured by tripped transformer
ax = axs[0, 0]; rec = d["ce_tubes"]["rec"] if "ce_tubes" in d else d["ce_rec"]; P = rec["paths"]; w = rec["w"]; comps = rec["comps"]
tt = np.linspace(0, T, P.shape[1])
idx = np.argsort(-w)[:60]
for i in idx:
    fl = flows(P[i]); r = int(np.argmax(comps[i]))
    ax.plot(tt, fl[:, r], color=C[r], lw=0.4, alpha=0.5)
fd = flows(d["det"])
ax.plot(t, fd[:, 0], color=C[0], lw=1.8, ls="--", label="G2, no noise"); ax.plot(t, fd[:, 1], color=C[1], lw=1.8, ls="--", label="G3, no noise")
ax.axhline(1, color=MUTED, lw=0.8); ax.set_xlabel("time after burst (s)"); ax.set_ylabel("GSU loading $F_i/F_i^{\\rm rate}$")
ax.legend(fontsize=6.5, loc="lower right"); ax.set_title("(a) loading on paths that trip", loc="left")
# (b) trip probability under each law
# v3: the fused-law probability is Z_beta[g] / Z_beta[1]; v2 plotted Z_beta[g] = E_R[g l1 l2] (see v3_e1_checks.py).
#     A bar for both corrections switched on (the deployed law Q_bbar, no weight) is added.
import json, os
v3 = json.load(open(DATA / "v3_e1_checks.json"))["normalization"] if os.path.exists(DATA / "v3_e1_checks.json") else None
ax = axs[0, 1]
labs = ["reference\n(preset\ndroop)", "droop\nretune", "GSU\nlimiter", "both on\n(deployed)", "fusion\n(product)"]
lp = [d[k]["logZ"] for k in ("R", "P1", "P2")]; sh = [d[k]["shares"][0] for k in ("R", "P1", "P2")]
if v3 is not None:
    lp += [v3["log_P_deployed_trip"], v3["log_P_fused_trip"]]; sh += [v3["shares_deployed"][0], d["Pstar"]["shares"][0]]
else:
    labs = labs[:3] + labs[4:]; lp += [d["Pstar"]["logZ"]]; sh += [d["Pstar"]["shares"][0]]
lp = np.array(lp) / np.log(10); sh = np.array(sh); x = np.arange(len(lp))
for i in range(len(lp)):
    p = 10**lp[i]
    ax.bar(i - 0.18, p * sh[i], color=C[0], width=0.34, label="G2" if i == 0 else None)
    ax.bar(i + 0.18, p * (1 - sh[i]), color=C[1], width=0.34, label="G3" if i == 0 else None)
    ax.text(i, max(p * sh[i], p * (1 - sh[i])) * 2.2, "%.1e" % p, ha="center", fontsize=6.5)
ax.set_yscale("log"); ax.set_ylim(1e-5, 0.5); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylabel("$P$(trip of G2 / of G3)"); ax.set_title("(b) trip probability by transformer", loc="left")
ax.legend(fontsize=6.5, loc="upper right")
# (c) instanton noise: a shared data-centre surge and route-specific branches
ax = axs[1, 0]; tn = t[:-1]
lab_ch = ["G1 mech.", "G2 mech.", "G3 mech.", "load 5", "load 6", "data centre"]
for r, ins in enumerate(d["inst"]):
    xi = ins["xi"] / np.sqrt(T / N)
    ax.plot(tn, xi[:, 5], color=C[r], lw=1.6, label="data-centre load, G%d route" % (r + 2))
    ax.plot(tn, xi[:, 1 + r], color=C[r], lw=1.0, ls=":", label="G%d mech. power, G%d route" % (r + 2, r + 2))
ax.set_xlabel("time after burst (s)"); ax.set_ylabel("instanton forcing $\\xi_n/\\sqrt{\\Delta t}$"); ax.legend(fontsize=5.8, loc="lower center", ncol=2, columnspacing=0.6, handlelength=1.4); ax.set_ylim(bottom=ax.get_ylim()[0] - 3.4)  # v3: legend below the curves
ax.set_title("(c) two instantons: trunk and branches", loc="left")
# (d) samplers
ax = axs[1, 1]
ce = [h["ess"] for h in d["ce_nominal"]]
ax.semilogy(range(len(ce)), ce, "o-", color=MUTED, label="adaptive (from nominal)")
import json  # v3: corrected-recursion reruns replace the v2 tube results when present
_ce2, _t2 = DATA / "v3_e1_ce2_s1.0.json", DATA / "v3_e1_tubes2_s1.0.json"
if _ce2.exists():
    ct = [h["ess"] for h in json.load(open(_ce2))["ce_hist"]]; ax.semilogy(range(len(ct)), ct, "s-", color=C[0], label="adaptive (from tubes)")
elif "ce_tubes" in d:
    ct = [h["ess"] for h in d["ce_tubes"][1.0]]; ax.semilogy(range(len(ct)), ct, "s-", color=C[0], label="adaptive (from tubes)")
ax.axhline(d["Pstar"]["ess"], color=MUTED, ls="--", lw=1, label="nominal SDE")
tube_ess = json.load(open(_t2))["ess_mean"] if _t2.exists() else d["tubes"]["ess"]
ax.axhline(max(tube_ess, 1e-5), color=C[2], ls=":", lw=1.4, label="Gaussian tubes")
_smc = DATA / "v3_e1_smc_s1.0.json"   # v3: guided and twisted SMC, final ESS/N averaged over five seeds
if _smc.exists():
    ax.axhline(np.mean([r["final_ess"] for r in json.load(open(_smc))["runs"]]), color=C[3], ls="-.", lw=1.4, label="guided and twisted SMC (final)")
ax.set_xlabel("refinement round $k$"); ax.set_ylabel("ESS$/N$"); ax.set_ylim(1e-5, 3e2); ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
ax.legend(fontsize=6.2, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.6)  # v3: two columns above the SMC line (axis extended, ticks stop at 1)
ax.set_title("(d) samplers for the fused law", loc="left")
save(fig, "e1g9_grid")
summ = {k: d[k] for k in ("R", "P1", "P2", "Pstar", "tubes", "ce_final", "laplace", "laplace_total")}
summ["J"] = [i["J"] for i in d["inst"]]; summ["energy"] = [(0.5 * (i["xi"]**2).sum(0)).tolist() for i in d["inst"]]
summ["ce_ess"] = ce; summ["ce_tubes"] = d.get("ce_tubes", {}).get(1.0); summ["ce_tubes_half"] = d.get("ce_tubes", {}).get(0.5); summ["ce_tubes_final"] = d.get("ce_tubes", {}).get("final"); summ["peak_det"] = fd.max(0).tolist()
dump("e1g9_summary", summ); print(summ)
