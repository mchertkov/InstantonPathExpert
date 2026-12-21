"""Shared plotting style and helpers for the path-expert experiments."""
import json, pathlib, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]            # .../experiments
FIG = ROOT.parent / "paper" / "figs"                            # PDFs for LaTeX go straight into the paper
PNG = ROOT / "figs_png"                                         # PNG previews (used by the notebooks)
DATA = ROOT / "data"
for _d in (FIG, PNG, DATA): _d.mkdir(parents=True, exist_ok=True)
# validated categorical palette (fixed order): blue, orange, aqua, yellow, violet
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "mathtext.fontset": "cm",
    "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
})

def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(PNG / f"{name}.png", dpi=110); plt.close(fig)

def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    (DATA / f"{name}.json").write_text(json.dumps(obj, indent=1, default=conv))

def weight_stats(logw):
    """Normalized-weight diagnostics from log-weights: ESS/N, relative second moment CV^2, log-mean."""
    logw = np.asarray(logw, float); m = logw.max(); w = np.exp(logw - m)
    mean = w.mean(); cv2 = w.var() / mean**2
    ess = w.sum()**2 / (w**2).sum() / len(w)
    return dict(logZ=np.log(mean) + m, cv2=cv2, ess=ess, relerr=np.sqrt(cv2 / len(w)))

def panel_label(ax, s):
    """Prefix the panel title with a bold letter, left-aligned (avoids collisions)."""
    t = ax.get_title()
    ax.set_title(""); ax.set_title(r"$\bf{(" + s + r")}$ " + t, loc="left")
