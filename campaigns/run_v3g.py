"""
Campagnes CORRIGEES du document 3 (recette V3).
[famille : campaigns (lancer les calculs)]
  G1 : fitness robuste avec les environnements v2 (centre de masse decale, pente, poussee, zone morte),
       verification des collisions entre pattes, bornes de F3 (m* >= 10 mm, A <= 120 mm),
       10 graines x 3 methodes (GA des encadrants, GA ameliore, CMA-ES).
  GR : rotation sur place (objectif : vitesse de rotation), 3 graines, GA ameliore.
Usage : python -m campaigns.run_v3g G1 0,1,...,9 40
"""
from robot.robot_config import KP as KP_REEL
import os, sys, pickle, time
import numpy as np
from multiprocessing import Pool
from simulation import sim
from optim import ga
from fitness import fitness_v3
from gait import gait_v3
from robot.robot_config import MODEL_PATH, RESULTS

URDF = MODEL_PATH
DT = 0.004
_EV = {}


class RotEvaluator(fitness_v3.EvaluatorV3):
    """Meme recette, mode rotation : l'objectif devient la vitesse de rotation (deg/s)."""

    def plan(self, x, **kw):
        kw.setdefault("mode", "rotation")
        return super().plan(x, **kw)

    def score(self, r):
        f, viol, v = super().score(r)
        T = r["duration"]
        yaw = np.degrees(r["dyaw"]) / T
        drift = 100 * np.hypot(r["dx"], r["dy"]) / T            # derive du centre, cm/s
        f = yaw - 2.0 * drift
        v.pop("plafond_v", None)
        # glissement rapporte a l'arc parcouru par les pieds
        return float(f), float(sum(v.values())), v

    def run(self, x, env=None, record=False, settle=0.5, plan=None, apriori=True):
        r = super().run(x, env, record, settle, plan, apriori)
        P = plan or self.plan(x)
        arc = max(abs(r["dyaw"]) * P.R_foot, 1e-3)
        r["slip_ratio"] = r["slip_net"] / arc
        r["F_obj"], r["viol"], r["viol_detail"] = self.score(r)
        r["F"] = r["F_obj"] if r["viol"] == 0 else -1000.0 - r["viol"]
        return r


def _init():
    ev = fitness_v3.EvaluatorV3(sim.Simulator(URDF, timestep=DT, kp=KP_REEL))
    ev.check_collision = True
    _EV["g"] = ev
    er = RotEvaluator(sim.Simulator(URDF, timestep=DT, kp=KP_REEL))
    er.check_collision = True
    _EV["r"] = er


def f_g(x, envs):
    return _EV["g"](x, envs)


def f_r(x, envs):
    return _EV["r"](x, envs)


def envs_k2(rng):
    return [fitness_v3.sample_env_v2(rng) for _ in range(2)]


def encoding_g():
    enc = ga.Encoding("v3")
    enc.low[7] = 0.010
    enc.high[3] = 0.120
    return enc


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(RESULTS / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def run_block(block, seeds, gens):
    pool = Pool(2, initializer=_init)
    enc = encoding_g()
    x0 = gait_v3.BASE.copy()
    t0 = time.time()
    for seed in seeds:
        if block == "G1":
            z0 = enc.encode(x0)
            runs = {
                "GA_encadrants": lambda: ga.ga_encadrants(f_g, x0, enc.low, enc.high, gens=gens, seed=seed, pool=pool,
                                                          env_sampler=envs_k2),
                "GA_ameliore": lambda: ga.ga_ameliore(f_g, enc, z0, gens=gens, seed=seed, pool=pool, env_sampler=envs_k2),
                "CMA_ES": lambda: ga.cmaes(f_g, enc, z0, gens=gens, seed=seed, pool=pool, env_sampler=envs_k2),
            }
        elif block == "GR":
            xr = x0.copy()
            xr[0], xr[1] = 4.0, 0.88          # marche 0 lente : point de depart faisable en rotation
            z0 = enc.encode(xr)
            runs = {"GA_ameliore_rotation": lambda: ga.ga_ameliore(f_r, enc, z0, gens=gens, seed=seed, pool=pool,
                                                                   env_sampler=envs_k2)}
        for name, fn in runs.items():
            h = fn()
            save(f"{block}_{name}_s{seed}", h)
            print(f"{block} {name} seed {seed}: best {h[-1]['best']:.3f} evals {h[-1]['nevals']} "
                  f"t={time.time()-t0:.0f}s x={np.round(h[-1]['best_x'], 3).tolist()}", flush=True)
    pool.close()


if __name__ == "__main__":
    run_block(sys.argv[1], tuple(int(s) for s in sys.argv[2].split(",")), int(sys.argv[3]))
