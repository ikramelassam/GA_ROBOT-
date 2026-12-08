"""
Campagnes d'optimisation de la recette V3. Usage : python -m campaigns.run_v3 <bloc> <graines> <generations>
[famille : campaigns (lancer les calculs)]
  F1 : V3, servos k_p = 15, environnement nominal  -> GA encadrants / GA ameliore / CMA-ES
  F2 : V3, k_p = 15, fitness robuste (2 environnements par generation) -> GA ameliore / CMA-ES
  F3 : comme F2 (GA ameliore) avec bornes reexaminees : m* >= 10 mm, A <= 120 mm
Resultats dans results/<bloc>_<methode>_s<graine>.pkl
"""
from robot.robot_config import KP as KP_REEL
import os, sys, pickle, time
import numpy as np
from multiprocessing import Pool
from simulation import sim
from optim import ga
from fitness import fitness, fitness_v3
from gait import gait_v3
from robot.robot_config import MODEL_PATH, RESULTS

URDF = MODEL_PATH
DT = 0.004
_EV = {}


def _init():
    _EV["v3"] = fitness_v3.EvaluatorV3(sim.Simulator(URDF, timestep=DT, kp=KP_REEL))


def f_v3(x, envs):
    return _EV["v3"](x, envs)


def envs_k2(rng):
    return [fitness.sample_env(rng) for _ in range(2)]


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(RESULTS / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def run_block(block, seeds, gens):
    pool = Pool(2, initializer=_init)
    enc = ga.Encoding("v3")
    x0 = gait_v3.BASE.copy()
    z0 = enc.encode(x0)
    t0 = time.time()
    for seed in seeds:
        if block == "F1":
            runs = {
                "GA_encadrants": lambda: ga.ga_encadrants(f_v3, x0, enc.low, enc.high, gens=gens, seed=seed, pool=pool),
                "GA_ameliore": lambda: ga.ga_ameliore(f_v3, enc, z0, gens=gens, seed=seed, pool=pool),
                "CMA_ES": lambda: ga.cmaes(f_v3, enc, z0, gens=gens, seed=seed, pool=pool),
            }
        elif block == "F3":
            # bornes reexaminees apres F1/F2 : marge minimale = budget d'incertitude du centre de masse
            # (10 mm), longueur de pas limitee par l'atteignabilite et non plus par une borne arbitraire
            enc3 = ga.Encoding("v3")
            enc3.low[7] = 0.010
            enc3.high[3] = 0.120
            z3 = enc3.encode(x0)
            runs = {
                "GA_ameliore_robuste_b": lambda: ga.ga_ameliore(f_v3, enc3, z3, gens=gens, seed=seed, pool=pool,
                                                                env_sampler=envs_k2),
            }
        elif block == "F2":
            runs = {
                "GA_ameliore_robuste": lambda: ga.ga_ameliore(f_v3, enc, z0, gens=gens, seed=seed, pool=pool,
                                                              env_sampler=envs_k2),
                "CMA_ES_robuste": lambda: ga.cmaes(f_v3, enc, z0, gens=gens, seed=seed, pool=pool, env_sampler=envs_k2),
            }
        for name, fn in runs.items():
            h = fn()
            save(f"{block}_{name}_s{seed}", h)
            print(f"{block} {name} seed {seed}: best {h[-1]['best']:.3f} evals {h[-1]['nevals']} "
                  f"t={time.time()-t0:.0f}s x={np.round(h[-1]['best_x'], 3).tolist()}", flush=True)
    pool.close()


if __name__ == "__main__":
    block = sys.argv[1]
    seeds = tuple(int(s) for s in sys.argv[2].split(","))
    gens = int(sys.argv[3])
    run_block(block, seeds, gens)
