"""Regenerates paper/figs/replications.pdf (Appendix G) from the cached replication runs, as notebook 04 does.
v3: the E1 axis is labelled log Z_{(1,1)}[g]; v2 called it log P(trip). The E1 tube-guide seeds come from the rerun
with the corrected Riccati recursion (v3_e1_tubes2_s1.0.json)."""
import sys, os, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import DATA, FIG, PNG, C, MUTED, INK, save
import matplotlib.pyplot as plt
display = Image = lambda *a, **k: None
rf = pickle.load(open(DATA / 'replications_flow.pkl', 'rb')); rg = pickle.load(open(DATA / 'replications_grid.pkl', 'rb'))
# v3: the E1 tube-guide replications in replications_grid.pkl used the v2 discrete Riccati recursion, whose constant term
# was wrong (p^T Sigma G^T p instead of p^T G^T Sigma p), so the or-mixture gave the G3 tube almost no weight. They are
# replaced by the rerun with the corrected recursion (v3_e1_scan.py tubes2 1.0: same guide, 5 seeds x 4e4 paths).
_t2 = DATA / 'v3_e1_tubes2_s1.0.json'
if _t2.exists():
    rg[('grid', 1.0)]['tubes'] = json.load(open(_t2))['runs']
rows = []
print('E2 (cylinder), five seeds, 4e4 paths each: mean ± sd across seeds')
for (kind, s), res in rf.items():
    for mode, lst in res.items():
        e = np.array([r['ess'] for r in lst]); z = np.array([r['logZ'] for r in lst]); se = np.array([r['relerr'] for r in lst])
        rows.append(('E2', s, mode, e.mean(), e.std(), z.mean(), z.std(), se.mean()))
        print(f"  s={s:<5} {mode:8s} ESS/N = {e.mean():.4f} ± {e.std():.4f}   logZ = {z.mean():.3f} ± {z.std():.3f}   (mean single-run rel.err {se.mean():.3f})")
print('E1 (grid, fusion), five seeds')
for (kind, s), res in rg.items():
    for mode, lst in res.items():
        e = np.array([r['ess'] for r in lst]); z = np.array([r['logZ'] for r in lst]); se = np.array([r['relerr'] for r in lst])
        rows.append(('E1', s, mode, e.mean(), e.std(), z.mean(), z.std(), se.mean()))
        print(f"  {mode:8s} ESS/N = {e.mean():.2e} ± {e.std():.2e}   logZ = {z.mean():.3f} ± {z.std():.3f}   (mean single-run rel.err {se.mean():.3f})")
json.dump(rows, open(DATA / 'replications_summary.json', 'w'), indent=1)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5)); plt.subplots_adjust(wspace=0.35)
ax = axs[0]; ss = sorted({s for (_, s) in rf})
for mode, c, mk in (('nominal', MUTED, 'o'), ('tubes', C[2], 's'), ('doob', INK, 'D')):
    for s in ss:
        e = [r['ess'] for r in rf[('flow', s)][mode]]
        ax.plot([s] * len(e), e, mk, color=c, alpha=0.35, ms=3)
    ax.errorbar(ss, [np.mean([r['ess'] for r in rf[('flow', s)][mode]]) for s in ss], [np.std([r['ess'] for r in rf[('flow', s)][mode]]) for s in ss],
                fmt=mk + '-', color=c, ms=4, capsize=2, label={'doob': 'exact Doob', 'tubes': 'Gaussian tubes'}.get(mode, mode))
ax.set_yscale('log'); ax.set_xlabel('noise level $s$'); ax.set_ylabel('ESS$/N$'); ax.set_title('(a) E2 samplers, 5 seeds', loc='left'); ax.legend(fontsize=6.5)
ax = axs[1]
for j, (mode, c) in enumerate((('nominal', MUTED), ('tubes', C[2]))):
    z = [r['logZ'] for r in rg[('grid', 1.0)][mode]]; se = [r['relerr'] for r in rg[('grid', 1.0)][mode]]
    ax.errorbar(np.arange(5) + 0.15 * j, z, se, fmt='o', color=c, ms=3.5, capsize=2, label={'tubes': 'Gaussian tubes'}.get(mode, mode) + ' (single-run s.e.)')
main = pickle.load(open(DATA / 'e1g9_s1.0.pkl', 'rb'))['Pstar']['logZ']
ax.axhline(main, color=INK, lw=0.8, ls='--', label=r'main run, $4\times10^5$ paths')
ax.set_xlabel('seed'); ax.set_ylabel('$\\log Z_{(1,1)}[g]$, fusion'); ax.set_title('(b) E3 estimates, 5 seeds', loc='left'); ax.legend(fontsize=6)  # v3: the axis is Z[g], not P(trip) (see v3_e1_checks.py)
save(fig, 'replications'); display(Image(str(PNG / 'replications.png')))
