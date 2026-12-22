"""Figures for the revised E2 (cylinder) experiment."""
import numpy as np, pickle, jax, jax.numpy as jnp
from common import *
import flow2 as F
import matplotlib.patches as mp

def load(tag):
    try: return pickle.load(open(DATA / f"e2v2_{tag}.pkl", "rb"))
    except FileNotFoundError: return None

S = [1.0, 0.8, 0.6, 0.45]; B = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
runs_s = {s: load(f"s{s}") for s in S}
runs_b = {b: (runs_s[0.6] if b == 0 else load(f"b{b}")) for b in B}
ROUTE_C = {(0, "over"): C[0], (0, "under"): C[4], (1, "under"): C[1], (1, "over"): C[3]}
ROUTE_L = {(0, "over"): "over $\\to$ upper", (0, "under"): "under $\\to$ upper", (1, "under"): "under $\\to$ lower", (1, "over"): "over $\\to$ lower"}

def background(ax, m, noise=True):
    X, Y = np.meshgrid(np.linspace(-3.5, 5, 340), np.linspace(-2.3, 2.3, 190)); P = np.stack([X, Y], -1).reshape(-1, 2)
    U = np.array(jax.vmap(m.U)(jnp.asarray(P))).reshape(190, 340, 2); inside = (X**2 + Y**2) < 1; U[inside] = np.nan
    if noise:
        sg = np.array(jax.vmap(m.sigval)(jnp.asarray(P))).reshape(190, 340); sg[inside] = np.nan
        im = ax.pcolormesh(X, Y, sg, cmap="Greys", shading="auto", alpha=0.55, vmin=0, vmax=np.nanmax(sg) * 1.1, rasterized=True)
    ax.streamplot(X, Y, U[..., 0], U[..., 1], color="#9a9a96", density=1.4, linewidth=0.5, arrowsize=0.6)
    ax.add_patch(plt.Circle((0, 0), 1, color="#c9c9c4", zorder=3)); ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=MUTED, lw=0.8, zorder=3))
    ax.set_aspect("equal"); ax.set_xlim(-3.5, 4.2); ax.set_ylim(-2.1, 2.1); ax.grid(False)
    ax.set_xticks([-3, -1, 1, 3]); ax.set_yticks([-2, 0, 2])
    return im if noise else None

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.18)
# (a) geometry
ax = fig.add_subplot(gs[0, 0]); m = F.Flow(s=0.6, b=1.0, target="bump")
im = background(ax, m)
for sgn in (1, -1):
    sp = F.SEP * np.array([1, sgn]); ax.plot(*sp, "o", color=INK, ms=3, zorder=5)
    ax.add_patch(plt.Circle(F.VUP * np.array([1, sgn]), m.rt, fill=False, color=C[2], lw=1.2, zorder=5))
X, Y = np.meshgrid(np.linspace(-0.5, 3.5, 200), np.linspace(-2, 2, 200)); P = np.stack([X, Y], -1).reshape(-1, 2)
chi = np.array(jax.vmap(m.chiA)(jnp.asarray(P))).reshape(200, 200); chi[(X**2 + Y**2) < 1] = np.nan
ax.contour(X, Y, chi, [0.5], colors=[C[3]], linewidths=1.0, linestyles="--")
ax.add_patch(plt.Circle(F.MID, 0.3, fill=False, color=C[1], lw=1.2, ls=":", zorder=5))
ax.plot(-3, 0, "o", color=INK, ms=4); ax.plot(2.835, 0, "x", color=INK, ms=4)
ax.text(-3.3, 0.25, "release", fontsize=7); ax.text(0.15, 1.15, "sep.", fontsize=7)
ax.text(1.0, 1.55, "$\\Delta U\\neq0$", color=C[1], fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5)); ax.text(2.95, 0.12, "closure", fontsize=7)
ax.text(1.45, -1.85, "$\\chi_A=\\chi_B$", color=C[3], fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5))
ax.set_title("(a) Föppl wake, noise amplitude $\\sigma(x)$, cameras", loc="left")
# (b) instanton tree at s = 0.6, b = 0 with target-distributed paths
for k, (axi, run, ttl) in enumerate(((fig.add_subplot(gs[0, 1]), runs_s[0.6], "(b) four instantons, $s=0.6$, $b=0$"),
                                     (fig.add_subplot(gs[1, 0]), runs_b[3.0], "(c) upper shear-layer disagreement $b=3$"))):
    if run is None: continue
    background(axi, F.Flow(s=0.6, b=run["b"], target="bump"), noise=False)
    for p in run["paths"][:120]: axi.plot(p[:, 0], p[:, 1], color="#6b6b66", lw=0.3, alpha=0.35, zorder=4)
    for key, ins in run["inst"].items():
        axi.plot(ins["path"][:, 0], ins["path"][:, 1], color=ROUTE_C[key], lw=1.6, zorder=6,
                 label="%s  $J=%.2f$" % (ROUTE_L[key], ins["J"]))
    if k == 0: axi.legend(loc="upper left", fontsize=5.8, handlelength=1.0, borderaxespad=0.1, frameon=True, framealpha=0.9, edgecolor="none")
    else:
        for i, (key, ins) in enumerate(run["inst"].items()): axi.text(-3.4, 1.85 - 0.3 * i, "$J=%.2f$" % ins["J"], color=ROUTE_C[key], fontsize=6.5)
    axi.set_title(ttl, loc="left")
# (d) shares vs b
ax = fig.add_subplot(gs[1, 1]); ax.set_title("(d) share of upper-vortex captures", loc="left")
bs = [b for b in B if runs_b[b] is not None]
tru = [runs_b[b]["doob"]["shares"][0] for b in bs]
lap = []; act = []
for b in bs:
    ins = runs_b[b]["inst"]; cu = np.logaddexp(ins[(0, "over")]["laplace"], ins[(0, "under")]["laplace"]); cl = np.logaddexp(ins[(1, "over")]["laplace"], ins[(1, "under")]["laplace"])
    lap.append(1 / (1 + np.exp(cl - cu)))
    ju = np.logaddexp(-ins[(0, "over")]["J"], -ins[(0, "under")]["J"]); jl = np.logaddexp(-ins[(1, "over")]["J"], -ins[(1, "under")]["J"])
    act.append(1 / (1 + np.exp(jl - ju)))
ax.plot(bs, tru, "o-", color=INK, label="exact (Doob-guided)")
ax.plot(bs, lap, "s--", color=C[2], label="Laplace (4 Gaussian tubes)")
ax.plot(bs, act, "^:", color=C[1], label="bare actions $e^{-J}$")
ax.set_xlabel("disagreement amplitude $b$"); ax.set_ylim(0, 0.55); ax.legend(fontsize=6.8)
save(fig, "e2cyl_geometry")

# ---------------------------------------------------------------- results vs noise
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4)); plt.subplots_adjust(wspace=0.42)
ss = [s for s in S if runs_s[s] is not None]
ax = axs[0]
tz = [runs_s[s]["doob"]["logZ"] for s in ss]
ax.plot(ss, tz, "o-", color=INK, label="exact")
ax.plot(ss, [runs_s[s]["laplace_total"] for s in ss], "s--", color=C[2], label="Laplace")
bare = [np.logaddexp.reduce([-v["J"] for v in runs_s[s]["inst"].values()]) for s in ss]
ax.plot(ss, bare, "^:", color=C[1], label="bare action")
ax.set_xlabel("noise level $s$"); ax.set_ylabel("$\\log Z$"); ax.legend(fontsize=6.5, loc="upper left"); ax.set_title("(a) capture probability", loc="left")
# v3 (editorial): inset with the error of log Z against the exact value: Laplace, and guided and twisted SMC
# (v3_e2_gsmc.json, b = 0, mean and SD over five seeds); resampling does not remove the bias of a mis-shaped twist.
import json as _json
_g = DATA / "v3_e2_gsmc.json"
if _g.exists():
    _gd = _json.load(open(_g)); _sg = sorted(v["s"] for k, v in _gd.items() if not k.startswith("_") and v["b"] == 0.0)
    _err = [np.array([r["logZ"] for r in _gd["s%s b0.0" % s_]["runs"]]) - _gd["s%s b0.0" % s_]["exact_logZ"] for s_ in _sg]
    ax.set_ylim(-9.6, 1.6); axi = ax.inset_axes([0.55, 0.05, 0.42, 0.27])
    axi.axhline(0, color=MUTED, lw=0.6)
    axi.plot(ss, np.array([runs_s[s]["laplace_total"] for s in ss]) - np.array(tz), "s--", color=C[2], ms=2.5, lw=0.8)
    axi.errorbar(_sg, [e.mean() for e in _err], yerr=[e.std(ddof=1) for e in _err], fmt="D", color=C[4], ms=2.5, lw=0.8, capsize=1.5)
    axi.set_ylim(-0.75, 0.45); axi.tick_params(labelsize=6, length=2, pad=1); axi.set_xticks([0.5, 1.0])
    axi.set_title("error in $\\log Z$", fontsize=6.2, pad=1.5)
    axi.text(0.04, 0.07, "guided and twisted SMC", color=C[4], fontsize=6, transform=axi.transAxes); axi.text(0.97, 0.8, "Laplace", color=C[2], fontsize=6, ha="right", transform=axi.transAxes)

ax = axs[1]
for lab, key, c, mk in (("nominal", "nominal", MUTED, "o"), ("Gaussian tubes", "tubes", C[2], "s"), ("exact Doob", "doob", INK, "D")):
    ax.semilogy(ss, [runs_s[s][key]["ess"] for s in ss], mk + "-", color=c, label=lab, ms=4)
ce_s = [s for s in ss if "ce_tubes" in runs_s[s]]
if ce_s:
    ax.semilogy(ce_s, [runs_s[s]["ce_nominal"][-1]["ess"] for s in ce_s], "v--", color=C[0], label="adaptive (from nominal)", ms=4)
    ax.semilogy(ce_s, [runs_s[s]["ce_tubes"][-1]["ess"] for s in ce_s], "^--", color=C[4], label="adaptive (from tubes)", ms=4)
ax.set_xlabel("noise level $s$"); ax.set_ylabel("ESS$/N$"); ax.set_ylim(1.5e-3, 60); ax.set_yticks([1e-2, 1e-1, 1]); ax.legend(fontsize=5.4, loc="upper center", ncol=2, handlelength=1.4, columnspacing=0.6); ax.set_title("(b) samplers", loc="left")
ax = axs[2]
for key in ((0, "over"), (0, "under")):
    ax.plot(bs, [runs_b[b]["inst"][key]["J"] for b in bs], "o-", color=ROUTE_C[key], label=ROUTE_L[key], ms=3.5)
    ax.plot(bs, [-runs_b[b]["inst"][key]["laplace"] for b in bs], "o--", color=ROUTE_C[key], ms=3, alpha=0.6)
ax.set_xlabel("$b$"); ax.set_ylabel("$J$ (solid), $-c_0$ (dashed)"); ax.set_ylim(2, 14.5); ax.legend(fontsize=6.0, loc="upper left", ncol=2, columnspacing=0.6); ax.set_title("(c) upper-vortex routes", loc="left")
save(fig, "e2cyl_results")
out = dict(s=ss, logZ=tz, laplace=[runs_s[s]["laplace_total"] for s in ss], bare=bare,
           ess={k: [runs_s[s][k]["ess"] for s in ss] for k in ("nominal", "tubes", "doob")},
           oracle=[runs_s[s]["oracle"]["logZ"] for s in ss], nominal=[runs_s[s]["nominal"]["logZ"] for s in ss],
           b=bs, share_true=tru, share_lap=lap, share_act=act)
for s in ce_s: out[f"ce_{s}"] = dict(nom=runs_s[s]["ce_nominal"], tub=runs_s[s]["ce_tubes"])
dump("e2cyl_summary", out); print(out)
