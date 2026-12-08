"""
Tome 3 : revalidation CORRIGEE des campagnes G1 (marche avant, 10 graines x 3 methodes) et GR (rotation).
[famille : campaigns (lancer les calculs)]
Protocole a trois ensembles :
  - entrainement : mondes tires a chaque generation pendant l'optimisation (sample_env_v2) ;
  - validation   : 20 mondes fixes (graine 777)  -> servent a CHOISIR la recette d'une methode ;
  - test         : 50 mondes fixes (graine 999)  -> servent a ANNONCER sa performance.
Une recette est faisable dans un monde si toutes les contraintes de la V3 sont respectees
(simulees ET a priori, y compris la distance entre pattes).
Sorties : results/g1_valid.json, results/gr_valid.json
"""
from robot.robot_config import KP as KP_REEL
import glob, json, os, pickle, re, sys
import numpy as np
from multiprocessing import Pool
from simulation import sim
from fitness import fitness, fitness_v3
from gait import gait_v3
from campaigns.run_v3g import RotEvaluator
from robot.robot_config import MODEL_PATH, RESULTS

URDF = MODEL_PATH
_E = {}


def _init():
    s4 = sim.Simulator(URDF, timestep=0.004, kp=KP_REEL)
    s2 = sim.Simulator(URDF, timestep=0.002, kp=KP_REEL)
    _E["e4"] = fitness_v3.EvaluatorV3(s4)
    _E["e2"] = fitness_v3.EvaluatorV3(s2)
    _E["e2"].check_collision = True
    _E["r4"] = RotEvaluator(sim.Simulator(URDF, timestep=0.004, kp=KP_REEL))
    _E["r2"] = RotEvaluator(sim.Simulator(URDF, timestep=0.002, kp=KP_REEL))
    _E["r2"].check_collision = True


def _summ(r):
    keep = ("dx", "dy", "dyaw", "duration", "fell", "clear_min_mm", "clear_mm", "slip_ratio", "sat", "F_obj", "viol",
            "marge_stat", "marge_zmp", "acc_max", "qd_max", "v_ideal", "dist_pattes", "cot", "F_max")
    out = {k: (float(r[k]) if not isinstance(r[k], (bool, np.bool_)) else bool(r[k])) for k in keep if k in r}
    out["viol_detail"] = r.get("viol_detail", {})
    out["v"] = 1000 * r["dx"] / r["duration"]
    out["yaw_rate"] = float(np.degrees(r["dyaw"]) / r["duration"])
    return out


def _job(a):
    mode, x, env = a
    x = np.asarray(x)
    if mode == "avant":
        if env is None:
            r = _E["e2"].run(x, None, apriori=True)
        else:
            r = _E["e4"].run(x, env, apriori=False)
    else:
        if env is None:
            r = _E["r2"].run(x, None, apriori=True)
        else:
            r = _E["r4"].run(x, env, apriori=False)
    return _summ(r)


APRIORI = ("vitesse_art", "zmp", "acceleration", "collision")


def feasible_env(m, nom):
    """Faisable dans un monde : contraintes simulees du monde + contraintes a priori (independantes du monde)."""
    sim_ok = m["viol"] == 0 or all(k in APRIORI for k in m["viol_detail"])
    ap_ok = not any(k in APRIORI for k in nom["viol_detail"])
    return bool(sim_ok and ap_ok)


def main(what="g1"):
    val, test = fitness_v3.env_sets()
    recipes = []
    if what == "g1":
        for f in sorted(glob.glob(str(RESULTS / "G1_*_s*.pkl"))):
            m = re.match(r"G1_(.+)_s(\d+)\.pkl", os.path.basename(f))
            h = pickle.load(open(f, "rb"))
            recipes.append((m.group(1), int(m.group(2)), np.asarray(h[-1]["best_x"], float)))
        if os.path.exists(RESULTS / "valid3_F3.json"):     # recette F3 du robot provisoire : absente pour le vrai robot
            F3 = json.load(open(RESULTS / "valid3_F3.json"))
            cands = [r for rs in F3.values() for r in rs]
            best = sorted(cands, key=lambda r: (r["rob_feas"], r["rob_v_med"]), reverse=True)[0]
            recipes.append(("F3_recommandee", 0, np.asarray(best["x"])))
        recipes.append(("Marche0_V3", 0, gait_v3.BASE.copy()))
        mode = "avant"
    else:
        for f in sorted(glob.glob(str(RESULTS / "GR_*_s*.pkl"))):
            m = re.match(r"GR_(.+)_s(\d+)\.pkl", os.path.basename(f))
            h = pickle.load(open(f, "rb"))
            recipes.append((m.group(1), int(m.group(2)), np.asarray(h[-1]["best_x"], float)))
        mode = "rotation"
    jobs, keys = [], []
    for meth, seed, x in recipes:
        jobs.append((mode, x.tolist(), None)); keys.append((meth, seed, "nom", -1))
        for i, e in enumerate(val):
            jobs.append((mode, x.tolist(), e)); keys.append((meth, seed, "val", i))
        for i, e in enumerate(test):
            jobs.append((mode, x.tolist(), e)); keys.append((meth, seed, "test", i))
    with Pool(2, initializer=_init) as p:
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
                key = "v" if mode == "avant" else "yaw_rate"
                vals = [m[key] if not m["fell"] else 0.0 for m in d[kind]]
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
    name = RESULTS / "g1_valid.json" if what == "g1" else RESULTS / "gr_valid.json"
    json.dump(out, open(name, "w"), indent=1)
    for meth, dd in out.items():
        print(meth)
        for seed, d in sorted(dd.items(), key=lambda kv: int(kv[0])):
            print("  s", seed, "nom v %.1f feas %s | val feas %.2f med %.1f | test feas %.2f med %.1f p10 %.1f | viol %s" % (
                d["nom"]["v"] if mode == "avant" else d["nom"]["yaw_rate"], d["nom_feas"], d["val_feas"], d["val_med"],
                d["test_feas"], d["test_med"], d["test_p10"], d["test_viol_count"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "g1")
