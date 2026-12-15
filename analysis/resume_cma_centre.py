"""
Comparaison GA_ameliore / CMA_ES / CMA_ES_centre sur les mondes de test de la campagne G1.
[famille : analysis (statistiques, figures, visualisation)]
Lit results/g1_valid.json (GA_ameliore, CMA_ES ; non modifie) et results/g1_valid_centre.json (CMA_ES_centre).
Ecrit results/cma_centre_resume.md.
Usage : python -m analysis.resume_cma_centre
"""
import json
import numpy as np
from analysis.stats_e1 import wilson
from robot.robot_config import RESULTS

METH = ["GA_ameliore", "CMA_ES", "CMA_ES_centre"]
N_TEST = 50


def resume():
    D = json.load(open(RESULTS / "g1_valid.json"))
    D.update(json.load(open(RESULTS / "g1_valid_centre.json")))
    out = {}
    for m in METH:
        S = D[m]
        graines = sorted(S, key=int)
        tf = [S[s]["test_feas"] for s in graines]
        tv = [S[s]["test_med"] for s in graines]
        best = max(graines, key=lambda s: (S[s]["val_feas"], S[s]["val_med"]))      # comme analysis/stats_g1.py
        k = int(round(S[best]["test_feas"] * N_TEST))
        cnt = {}
        for s in graines:
            for r, c in S[s]["test_viol_count"].items():
                cnt[r] = cnt.get(r, 0) + c
        out[m] = dict(graines=graines, tf=tf, tf_med=float(np.median(tf)), tv=tv, tv_med=float(np.median(tv)),
                      best=best, best_val=S[best]["val_feas"], best_tf=S[best]["test_feas"], best_k=k,
                      best_ci=wilson(k, N_TEST), viol=sorted(cnt.items(), key=lambda kv: -kv[1]),
                      n_mondes=N_TEST * len(graines))
    return out


def pct(x):
    return f"{100 * x:.0f} %"


def main():
    R = resume()
    L = ["# CMA-ES : meilleure note vue (CMA_ES) contre centre de la loi (CMA_ES_centre)", "",
         "Campagne G1, même budget pour les trois méthodes : population 24, 30 générations, 2 mondes tirés au hasard",
         "par génération (720 évaluations), même départ (marche 0 V3), graines 0 à 4.",
         "Validation : 20 mondes (graine 777) ; test : 50 mondes (graine 999). Une chute compte pour 0 mm/s.", "",
         "## Part de mondes de test valides, par graine", "",
         "| Méthode | s0 | s1 | s2 | s3 | s4 | Médiane | Vitesse médiane en test (mm/s) |",
         "|---|---|---|---|---|---|---|---|"]
    for m, o in R.items():
        L.append(f"| {m} | " + " | ".join(pct(x) for x in o["tf"]) + f" | **{pct(o['tf_med'])}** | {o['tv_med']:.1f} |")
    L += ["", "Vitesse médiane en test par graine (mm/s) :", ""]
    for m, o in R.items():
        L.append(f"- {m} : " + ", ".join(f"s{s} {v:.1f}" for s, v in zip(o["graines"], o["tv"])))
    L += ["", "## Graine retenue sur la validation (annoncée sur le test)", "",
          "| Méthode | Graine retenue | Validation | Test valides | IC de Wilson 95 % |", "|---|---|---|---|---|"]
    for m, o in R.items():
        lo, hi = o["best_ci"]
        L.append(f"| {m} | s{o['best']} | {pct(o['best_val'])} | {o['best_k']}/{N_TEST} ({pct(o['best_tf'])}) | "
                 f"[{pct(lo)} ; {pct(hi)}] |")
    L += ["", "## Règles les plus souvent enfreintes (mondes de test, 5 graines cumulées)", "",
          "| Méthode | Règles (nombre de mondes en infraction / total) |", "|---|---|"]
    for m, o in R.items():
        regles = ", ".join(f"{r} {c}/{o['n_mondes']}" for r, c in o["viol"][:4]) or "aucune"
        L.append(f"| {m} | {regles} |")
    (RESULTS / "cma_centre_resume.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
