"""De COMBIEN chaque regle est-elle depassee ?  Lit results/g1_valid.json (les 50 mondes de test de chaque recette).
[famille : analysis (statistiques, figures, visualisation)]
Usage : python -m analysis.detail_violations                 -> toutes les recettes, une ligne chacune
        python -m analysis.detail_violations GA_ameliore 4   -> le detail pour une recette
Regles (fitness_v3.py) : couple <= 90 %, glissement <= 0,5 , levee >= 12 mm."""
import sys, json
import numpy as np
from robot.robot_config import RESULTS

SAT_MAX, SLIP_MAX, CLEAR_MIN = 0.90, 0.5, 12.0
D = json.load(open(RESULTS / "g1_valid.json"))


def resume(meth, seed):
    T = [r for r in D[meth][str(seed)]["test"] if r]
    n = len(T)
    sat = np.array([r["sat"] for r in T]) * 100
    slip = np.array([r["slip_ratio"] for r in T])
    clr = np.array([r["clear_min_mm"] for r in T])
    chute = sum(bool(r["fell"]) for r in T)
    ok = sum(r["viol"] == 0 for r in T)
    # "presque faisable" : couple <= 95 % (le couple est plafonne a 100 % : 100 % = moteur au maximum), glissement <= 0,75, levee >= 9 mm, pas de chute
    presque = sum((s <= 95) and (g <= 0.75) and (c >= 9) and (not f) for s, g, c, f in
                  zip(sat, slip, clr, [bool(r["fell"]) for r in T]))
    return dict(n=n, ok=ok, presque=presque, chute=chute, sat=sat, slip=slip, clr=clr)


def ligne(meth, seed):
    r = resume(meth, seed)
    print(f"{meth:14s} s{seed} | valide {r['ok']:2d}/{r['n']} | presque valide {r['presque']:2d}/{r['n']} | chutes {r['chute']} | "
          f"couple max median {np.median(r['sat']):5.1f} % (p90 {np.percentile(r['sat'], 90):5.1f} %) | "
          f"glissement median {np.median(r['slip']):.2f} | levee min median {np.median(r['clr']):5.1f} mm")


def detail(meth, seed):
    r = resume(meth, seed)
    print(f"\n=== {meth} graine {seed} : {r['n']} mondes de test ===")
    for nom, v, lim, sens in (("couple max (%)", r["sat"], SAT_MAX * 100, "<="),
                              ("glissement", r["slip"], SLIP_MAX, "<="),
                              ("levee min (mm)", r["clr"], CLEAR_MIN, ">=")):
        bad = (v > lim) if sens == "<=" else (v < lim)
        print(f"{nom:16s} regle {sens} {lim:g} | median {np.median(v):7.2f} | min {v.min():7.2f} | max {v.max():7.2f} | "
              f"regle violee dans {int(bad.sum())}/{r['n']} mondes")
    print(f"mondes ou la recette est valide : {r['ok']}/{r['n']} ; 'presque' valide (couple<=95 %, glissement<=0,75, levee>=9 mm) : {r['presque']}/{r['n']} ; chutes : {r['chute']}")


if len(sys.argv) >= 3:
    detail(sys.argv[1], sys.argv[2])
else:
    for m in D:
        for s in D[m]:
            if D[m][s]["test"]:
                ligne(m, s)