"""Tous les resultats de la campagne G1 (10 graines x 3 methodes) + rejouer une recette trouvee.
[famille : analysis (statistiques, figures, visualisation)]

    python -m analysis.voir_resultats                          -> tableau : pour chaque methode et chaque graine, la recette trouvee
    python -m analysis.voir_resultats GA_ameliore 3            -> fenetre 3D de la recette trouvee par cette methode, graine 3
    python -m analysis.voir_resultats GA_ameliore 3 --video    -> ecrit films/marche_GA_ameliore_s3.gif (sans fenetre)
    python -m analysis.voir_resultats F3_recommandee 0         -> la recette recommandee du tome 3
Methodes : GA_encadrants, GA_ameliore, CMA_ES, F3_recommandee, Marche0_V3.
"""
import sys, json
import numpy as np
from gait import gait_v3
from robot.robot_config import RESULTS

D = json.load(open(RESULTS / "g1_valid.json"))


def tableau():
    print("v = vitesse mediane sur le test (mm/s) ; faisable = part des 50 mondes de test ou la recette respecte toutes les contraintes")
    print("gene : " + "  ".join(f"{n}({u})" if u else n for n, u in zip(gait_v3.NAMES, gait_v3.UNITS)))
    for meth in ("GA_encadrants", "GA_ameliore", "CMA_ES"):
        print(f"\n=== {meth} ===")
        for s, r in D[meth].items():
            x = np.array(r["x"])
            xs = [x[0], x[1], x[2], 1000 * x[3], 1000 * x[4], 1000 * x[5], 1000 * x[6], 1000 * x[7], x[8]]
            print(f" graine {s}: v={r['test_med']:5.1f}  faisable={r['test_feas']:.2f}  recette=" + " ".join(f"{v:7.3f}" for v in xs))


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if not v.startswith("--")]
    if len(a) < 2:
        tableau()
        sys.exit()
    x = np.array(D[a[0]][a[1]]["x"], float)
    from analysis import voir_v3
    if "--video" in sys.argv:
        voir_v3.video(x, fichier=f"marche_{a[0]}_s{a[1]}.gif")
    else:
        voir_v3.fenetre(x)
