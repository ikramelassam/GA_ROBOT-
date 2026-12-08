"""Tome 3 : convergence de la campagne G1 (meilleure note faisable et part de notes faisables).
[famille : analysis (statistiques, figures, visualisation)]"""
import glob, pickle, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.style import C, INK2, W
from robot.robot_config import FIGS, RESULTS

LAB = {"GA_encadrants": "GA des encadrants", "GA_ameliore": "GA amélioré", "CMA_ES": "CMA-ES"}
fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
for i, m in enumerate(LAB):
    H = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(RESULTS / f"G1_{m}_s*.pkl")))]
    ev = np.median(np.array([[h["nevals"] for h in hh] for hh in H]), 0)
    best = np.array([[h["best"] if h["best"] > 0 else np.nan for h in hh] for hh in H])
    ax[0].plot(ev, np.nanmedian(best, 0), color=C[i], label=LAB[m])
    ax[0].fill_between(ev, np.nanmin(best, 0), np.nanmax(best, 0), color=C[i], alpha=0.15, lw=0)
    feas = np.array([[1.0 if h["best"] > 0 else 0.0 for h in hh] for hh in H])
    ax[1].plot(ev, 100 * feas.mean(0), color=C[i])
    print(m, "graines dont la meilleure note finale est faisable :", int(feas[:, -1].sum()), "/", len(H))
ax[0].set_xlabel("évaluations"); ax[0].set_ylabel("meilleure note faisable (cm/s)")
ax[1].set_xlabel("évaluations"); ax[1].set_ylabel("élite faisable dans les 2 mondes (% des graines)"); ax[1].set_ylim(0, 105)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "g1_convergence.pdf"); plt.close(fig)
