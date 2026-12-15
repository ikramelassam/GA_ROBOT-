"""
Validation de la variante CMA_ES_centre (CMA-ES, recette finale = centre de la loi de recherche).
[famille : campaigns (lancer les calculs)]
Meme protocole que campaigns/validate_g1.py : monde normal (pas 0,002 s, collisions verifiees),
20 mondes de validation (graine 777), 50 mondes de test (graine 999).
Lit seulement results/G1_CMA_ES_centre_s*.pkl ; ecrit results/g1_valid_centre.json (g1_valid.json n'est pas touche).
Usage : python -m campaigns.validate_g1_centre
"""
import glob, json, os, pickle, re
import numpy as np
from multiprocessing import Pool
from fitness import fitness_v3
from campaigns.validate_g1 import _init, _job, feasible_env
from robot.robot_config import RESULTS


def main():
    val, test = fitness_v3.env_sets()                       # memes mondes 777 / 999 que validate_g1
    recipes = []
    for f in sorted(glob.glob(str(RESULTS / "G1_CMA_ES_centre_s*.pkl"))):
        m = re.match(r"G1_(.+)_s(\d+)\.pkl", os.path.basename(f))
        h = pickle.load(open(f, "rb"))
        recipes.append((m.group(1), int(m.group(2)), np.asarray(h[-1]["best_x"], float)))
    mode = "avant"
    # --- a partir d'ici : meme calcul que validate_g1.main() ---
    jobs, keys = [], []
    for meth, seed, x in recipes:
        jobs.append((mode, x.tolist(), None)); keys.append((meth, seed, "nom", -1))
        for i, e in enumerate(val):
            jobs.append((mode, x.tolist(), e)); keys.append((meth, seed, "val", i))
        for i, e in enumerate(test):
            jobs.append((mode, x.tolist(), e)); keys.append((meth, seed, "test", i))
    with Pool(os.cpu_count(), initializer=_init) as p:      # seule difference : tous les coeurs (vitesse seulement)
        res = p.map(_job, jobs, chunksize=4)
    out = {}
    for (meth, seed, kind, i), r in zip(keys, res):
        d = out.setdefault(meth, {}).setdefault(str(seed), {"nom": None, "val": [], "test": []})
        if kind == "nom":
            d["nom"] = r
        else:
            d[kind].append(r)
    for meth, dd in out.items():
        for seed, d in dd.items():
            x = [r for r in recipes if r[0] == meth and str(r[1]) == seed][0][2]
            d["x"] = x.tolist()
            for kind in ("val", "test"):
                feas = [feasible_env(m, d["nom"]) for m in d[kind]]
                d[kind + "_feas"] = float(np.mean(feas))
                vals = [m["v"] if not m["fell"] else 0.0 for m in d[kind]]
                d[kind + "_med"] = float(np.median(vals))
                d[kind + "_p10"] = float(np.percentile(vals, 10))
                d[kind + "_clear_med"] = float(np.median([m["clear_min_mm"] for m in d[kind]]))
                d[kind + "_slip_med"] = float(np.median([m["slip_ratio"] for m in d[kind]]))
                d[kind + "_falls"] = int(np.sum([m["fell"] for m in d[kind]]))
                cnt = {}
                for m in d[kind]:
                    for k in m["viol_detail"]:
                        cnt[k] = cnt.get(k, 0) + 1
                d[kind + "_viol_count"] = cnt
            d["nom_feas"] = bool(d["nom"]["viol"] == 0)
    json.dump(out, open(RESULTS / "g1_valid_centre.json", "w"), indent=1)
    for meth, dd in out.items():
        print(meth)
        for seed, d in sorted(dd.items(), key=lambda kv: int(kv[0])):
            print("  s", seed, "nom v %.1f feas %s | val feas %.2f med %.1f | test feas %.2f med %.1f p10 %.1f | viol %s" % (
                d["nom"]["v"], d["nom_feas"], d["val_feas"], d["val_med"],
                d["test_feas"], d["test_med"], d["test_p10"], d["test_viol_count"]), flush=True)


if __name__ == "__main__":
    main()
