"""
Tome 3 : statistiques de la campagne corrigee G1 (10 graines x 3 methodes) et figure de synthese.
[famille : analysis (statistiques, figures, visualisation)]
Lit results/g1_valid.json et les historiques G1_*.pkl. Ecrit results/stats_G1.json, doc_v3/tab_G1.tex, figs/g1_synthese.pdf
"""
import glob, json, pickle, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from analysis.stats_e1 import a12, wilson, fr
from analysis.style import C, INK, INK2, W
from robot.robot_config import FIGS, RESULTS, ROOT

METH = ["GA_encadrants", "GA_ameliore", "CMA_ES"]
LAB = {"GA_encadrants": "GA des encadrants", "GA_ameliore": "GA amélioré", "CMA_ES": "CMA-ES"}


def main():
    import os; os.makedirs(ROOT / "doc_v3", exist_ok=True); os.makedirs(RESULTS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    D = json.load(open(RESULTS / "g1_valid.json"))
    out = {}
    for m in METH:
        seeds = D[m]
        tf = np.array([seeds[s]["test_feas"] for s in seeds])
        vf = np.array([seeds[s]["val_feas"] for s in seeds])
        tv = np.array([seeds[s]["test_med"] for s in seeds])
        tp = np.array([seeds[s]["test_p10"] for s in seeds])
        nv = np.array([seeds[s]["nom"]["v"] for s in seeds])
        X = np.array([seeds[s]["x"] for s in seeds])
        # choix sur la validation, annonce sur le test
        best = max(seeds, key=lambda s: (seeds[s]["val_feas"], seeds[s]["val_med"]))
        k = int(round(seeds[best]["test_feas"] * 50))
        hist = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(RESULTS / f"G1_{m}_s*.pkl")))]
        feas_gen = [next((h["gen"] for h in hh if h["best"] > -500), None) for hh in hist]
        out[m] = dict(test_feas=tf.tolist(), val_feas=vf.tolist(), test_v=tv.tolist(), test_p10=tp.tolist(), nom_v=nv.tolist(),
                      tf_med=float(np.median(tf)), tf_q1=float(np.percentile(tf, 25)), tf_q3=float(np.percentile(tf, 75)),
                      vf_med=float(np.median(vf)), tv_med=float(np.median(tv)), tp_med=float(np.median(tp)),
                      nv_med=float(np.median(nv)), best_seed=best, best_val_feas=seeds[best]["val_feas"],
                      best_test_feas=seeds[best]["test_feas"], best_test_ci=wilson(k, 50), best_test_v=seeds[best]["test_med"],
                      best_x=seeds[best]["x"], genes_med=np.median(X, 0).tolist(), genes_min=X.min(0).tolist(),
                      genes_max=X.max(0).tolist(), clear_med=float(np.median([seeds[s]["test_clear_med"] for s in seeds])),
                      slip_med=float(np.median([seeds[s]["test_slip_med"] for s in seeds])),
                      optimism=float(np.median(vf - tf)), first_feasible_gen=feas_gen,
                      nom_marge=float(np.median([seeds[s]["nom"]["marge_stat"] for s in seeds])),
                      nom_acc=float(np.median([seeds[s]["nom"]["acc_max"] for s in seeds])),
                      nom_qd=float(np.median([seeds[s]["nom"]["qd_max"] for s in seeds])),
                      nom_dist=float(np.median([seeds[s]["nom"].get("dist_pattes", np.nan) for s in seeds])),
                      viol=_count(seeds))
    tests = {}
    for a, b in (("CMA_ES", "GA_encadrants"), ("GA_ameliore", "GA_encadrants"), ("CMA_ES", "GA_ameliore")):
        for key in ("test_feas", "test_v"):
            x, y = out[a][key], out[b][key]
            tests[f"{a}>{b}:{key}"] = dict(p=float(mannwhitneyu(x, y, alternative="greater").pvalue), A12=float(a12(x, y)))
    out["tests"] = tests
    for extra in ("F3_recommandee", "Marche0_V3"):
        if extra not in D:      # la recette F3 du robot provisoire n'existe pas pour le vrai robot
            continue
        d = D[extra]["0"]
        out[extra] = dict(test_feas=d["test_feas"], test_v=d["test_med"], val_feas=d["val_feas"], nom_v=d["nom"]["v"],
                          viol=d["test_viol_count"], nom_viol=d["nom"]["viol_detail"])
    json.dump(out, open(RESULTS / "stats_G1.json", "w"), indent=1)
    # tableau
    rows = []
    for m in METH:
        o = out[m]
        lo, hi = o["best_test_ci"]
        rows.append(f"{LAB[m]} & 10 & {fr(o['nv_med'])} & {fr(100 * o['vf_med'], 0)} & {fr(100 * o['tf_med'], 0)} "
                    f"[{fr(100 * o['tf_q1'], 0)}–{fr(100 * o['tf_q3'], 0)}] & {fr(o['tv_med'])} & {fr(o['tp_med'])} & "
                    f"{fr(100 * o['best_test_feas'], 0)} [{fr(100 * lo, 0)}–{fr(100 * hi, 0)}]\\\\")
    for extra, lab in (("F3_recommandee", "Recette F3 (tome précédent)"), ("Marche0_V3", "Marche 0 V3")):
        if extra not in out:
            continue
        o = out[extra]
        rows.append(f"{lab} & 1 & {fr(o['nom_v'])} & {fr(100 * o['val_feas'], 0)} & {fr(100 * o['test_feas'], 0)} & "
                    f"{fr(o['test_v'])} & — & —\\\\")
    tab = ["\\begin{center}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
           "\\textbf{Méthode} & \\textbf{n} & \\textbf{$v$ nom.} & \\textbf{Faisable val.} & \\textbf{Faisable test} & "
           "\\textbf{$v$ test} & \\textbf{$v$ 10\\,\\%} & \\textbf{Choisie, test [IC 95\\,\\%]}\\\\",
           " & & mm/s & \\% & \\% & mm/s & mm/s & \\%\\\\", "\\midrule"] + rows + [
           "\\bottomrule", "\\end{tabular}",
           "\\captionof{table}{Campagne G1 corrigée (marche avant, 40 générations, note robuste avec mondes v2, distance entre pattes "
           "vérifiée). Médianes sur 10 graines. « Faisable » : proportion de mondes où \\emph{toutes} les contraintes sont respectées "
           "(20 mondes de validation, 50 mondes de test). Dernière colonne : la graine choisie sur la validation, annoncée sur le test, "
           "avec l'intervalle de Wilson.}", "\\label{tab:G1}", "\\end{center}"]
    open(ROOT / "doc_v3/tab_G1.tex", "w").write("\n".join(tab))
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    for i, m in enumerate(METH):
        o = out[m]
        n_s = len(o["test_feas"])
        xs = np.full(n_s, i) + np.linspace(-0.15, 0.15, n_s)
        ax[0].scatter(xs, 100 * np.array(o["test_feas"]), color=C[i], s=14)
        ax[0].hlines(100 * o["tf_med"], i - 0.25, i + 0.25, color=INK, lw=1.5)
        ax[1].scatter(o["test_v"], 100 * np.array(o["test_feas"]), color=C[i], s=14, label=LAB[m])
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([LAB[m] for m in METH], fontsize=7)
    ax[0].set_ylabel("mondes de test faisables (%)"); ax[0].set_ylim(0, 105)
    ax[1].set_xlabel("vitesse médiane en test (mm/s)"); ax[1].set_ylabel("faisables (%)"); ax[1].set_ylim(0, 105)
    ax[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(FIGS / "g1_synthese.pdf"); plt.close(fig)
    for m in METH:
        print(m, {k: (np.round(np.array(v, dtype=float), 3).tolist() if isinstance(v, (list, np.ndarray)) else (round(v, 3) if isinstance(v, float) else v))
                  for k, v in out[m].items() if k not in ("test_feas", "val_feas", "test_v", "test_p10", "nom_v", "best_x")})
    for k, v in tests.items():
        print(k, v)


def _count(seeds):
    c = {}
    for s in seeds.values():
        for k, n in s["test_viol_count"].items():
            c[k] = c.get(k, 0) + n
    return c


if __name__ == "__main__":
    main()
