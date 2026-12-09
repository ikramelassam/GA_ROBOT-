"""Tous les resultats des campagnes G1 (marche avant) et GR (rotation) + rejouer une recette trouvee.
[famille : analysis (statistiques, figures, visualisation)]

    python -m analysis.voir_resultats                          -> tableaux : pour chaque methode et chaque graine, la recette trouvee
    python -m analysis.voir_resultats GA_ameliore 3            -> note officielle + regles depassees, puis fenetre 3D (graine 3)
    python -m analysis.voir_resultats GA_ameliore 3 --video    -> ecrit films/marche_GA_ameliore_s3.gif (sans fenetre)
    python -m analysis.voir_resultats GA_ameliore 3 --pente 3 --charge --traces-pieds   -> memes options que voir_v3
    python -m analysis.voir_resultats GA_ameliore_rotation 0   -> une recette de rotation (campagne GR), si elle existe
Methodes G1 : GA_encadrants, GA_ameliore, CMA_ES, Marche0_V3 (et F3_recommandee si presente).
Methode GR  : GA_ameliore_rotation (results/gr_valid.json, ou a defaut results/GR_*.pkl).
Toutes les options (environnement, affichage, sorties) : python -m analysis.voir_resultats --help
"""
import argparse, glob, json, os, pickle, re
import numpy as np
from gait import gait_v3
from analysis import voir_v3
from robot.robot_config import RESULTS

COMMANDE_GR = "python -m campaigns.run_v3g GR 0,1,2 40"


def charger_g1():
    p = RESULTS / "g1_valid.json"
    return json.load(open(p)) if p.exists() else {}


def charger_gr():
    """Resultats de rotation : (dictionnaire au format de g1_valid.json, source) ; ({}, None) s'il n'y en a pas."""
    p = RESULTS / "gr_valid.json"
    if p.exists():
        return json.load(open(p)), "gr_valid.json"
    out = {}
    for f in sorted(glob.glob(str(RESULTS / "GR_*_s*.pkl"))):        # historiques bruts, pas encore valides
        m = re.match(r"GR_(.+)_s(\d+)\.pkl", os.path.basename(f))
        h = pickle.load(open(f, "rb"))
        out.setdefault(m.group(1), {})[m.group(2)] = {"x": np.asarray(h[-1]["best_x"], float).tolist(), "best": h[-1]["best"]}
    return out, ("GR_*.pkl" if out else None)


def ligne_recette(x):
    x = np.asarray(x, float)
    xs = [x[0], x[1], x[2], 1000 * x[3], 1000 * x[4], 1000 * x[5], 1000 * x[6], 1000 * x[7], x[8]]
    return " ".join(f"{v:7.3f}" for v in xs)


def tableau():
    print("gene : " + "  ".join(f"{n}({u})" if u else n for n, u in zip(gait_v3.NAMES, gait_v3.UNITS)))
    G1 = charger_g1()
    print("\n##### Campagne G1 (marche avant) #####")
    if not G1:
        print("aucun resultat G1 : lancer python -m campaigns.tout_relancer complet (ou campaigns.run_v3g G1 ... puis campaigns.validate_g1 g1)")
    else:
        print("v = vitesse mediane sur le test (mm/s) ; faisable = part des 50 mondes de test ou la recette respecte toutes les contraintes")
        for meth in ("GA_encadrants", "GA_ameliore", "CMA_ES"):
            if meth not in G1:
                continue
            print(f"\n=== {meth} ===")
            for s, r in G1[meth].items():
                print(f" graine {s}: v={r['test_med']:5.1f}  faisable={r['test_feas']:.2f}  recette=" + ligne_recette(r["x"]))
    GR, source = charger_gr()
    print("\n##### Campagne GR (rotation sur place) #####")
    if not GR:
        print(f"aucun resultat de rotation : lancer {COMMANDE_GR}")
        print("(puis python -m campaigns.validate_g1 gr pour les valider sur les mondes de validation et de test)")
        return
    if source == "gr_valid.json":
        print("lacet = vitesse de rotation mediane sur le test (deg/s) ; faisable = part des 50 mondes de test")
    else:
        print("resultats NON valides (historiques GR_*.pkl) : lancer python -m campaigns.validate_g1 gr ; note = meilleure note d'optimisation")
    for meth, graines in GR.items():
        print(f"\n=== {meth} ===")
        for s, r in graines.items():
            if source == "gr_valid.json":
                print(f" graine {s}: lacet={r['test_med']:5.2f}  faisable={r['test_feas']:.2f}  recette=" + ligne_recette(r["x"]))
            else:
                print(f" graine {s}: note={r['best']:8.3f}  recette=" + ligne_recette(r["x"]))


def trouver(meth, graine):
    """(recette, mode, resultats de validation ou None) de la methode et de la graine demandees."""
    G1 = charger_g1()
    if meth in G1 and graine in G1[meth]:
        return np.array(G1[meth][graine]["x"], float), "avant", G1[meth][graine]
    GR, source = charger_gr()
    if meth in GR and graine in GR[meth]:
        r = GR[meth][graine]
        return np.array(r["x"], float), "rotation", (r if source == "gr_valid.json" else None)
    connues = sorted(set(G1) | set(GR))
    msg = f"recette introuvable : {meth} graine {graine}. Methodes disponibles : {', '.join(connues) or 'aucune'}"
    if "rotation" in meth and not GR:
        msg += f"\naucun resultat de rotation : lancer {COMMANDE_GR}"
    raise SystemExit(msg)


def resume_validation(r, mode):
    if r is None or "test_feas" not in r:
        return
    unite = "deg/s" if mode == "rotation" else "mm/s"
    print(f"Validation (campagne) : faisable {100 * r['val_feas']:.0f} % des 20 mondes de validation, "
          f"{100 * r['test_feas']:.0f} % des 50 mondes de test ; mediane test {r['test_med']:.2f} {unite}, "
          f"10 % les plus mauvais {r['test_p10']:.2f} {unite}, chutes {r['test_falls']}")
    if r.get("test_viol_count"):
        print("Regles depassees dans les mondes de test (nombre de mondes) : " +
              ", ".join(f"{k} {n}" for k, n in sorted(r["test_viol_count"].items(), key=lambda kv: -kv[1])))


def options():
    p = argparse.ArgumentParser(prog="python -m analysis.voir_resultats",
                                description="Resultats des campagnes G1 et GR ; rejouer une recette trouvee.",
                                epilog=voir_v3.AIDE_TOUCHES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("methode", nargs="?", help="ex. GA_ameliore, CMA_ES, Marche0_V3, GA_ameliore_rotation (sans : tableaux)")
    p.add_argument("graine", nargs="?", help="numero de graine (0 pour Marche0_V3)")
    p.add_argument("--mode", choices=list(voir_v3.MODES), default=None,
                   help="force le mode (defaut : avant pour G1, rotation pour GR)")
    return voir_v3.ajouter_options(p, recette_cli=False)


if __name__ == "__main__":
    a = options().parse_args()
    if a.methode is None or a.graine is None:
        tableau()
        raise SystemExit
    x, mode, valid = trouver(a.methode, a.graine)
    a.mode = a.mode or mode
    print(f"Recette {a.methode} graine {a.graine} (mode {a.mode}) : " + ligne_recette(x))
    resume_validation(valid, mode)
    # note officielle et regles depassees, dans le monde choisi par les options (nominal par defaut)
    voir_v3.note_officielle(voir_v3.recette(a.mode, x, voir_v3.genes_cli(a)), a.mode, voir_v3.environnement(a), a.kp,
                            not a.sans_balancement)
    print()
    a.fitness = False                   # deja affichee ci-dessus
    voir_v3.lancer(a, x, fichier=f"marche_{a.methode}_s{a.graine}.gif")
