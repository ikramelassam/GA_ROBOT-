"""
Analyses complementaires du tome 3.
[famille : campaigns (lancer les calculs)]
  price : prix de la marge (methode epsilon-contrainte) : pour m* fixe dans {5,10,15,20,25} mm, CMA-ES optimise les
          8 autres genes (note nominale, contraintes V3, distance entre pattes) ; puis chaque optimum est teste
          dans les 50 mondes de test. -> results/prix_marge.json, figs/prix_marge.pdf
  sobol : sensibilite globale (indices de Sobol, SALib) de la vitesse et du lever minimal sur les 9 genes.
          -> results/sobol_v3.json, figs/sobol_v3.pdf
  ident : identification de la souplesse en simulation : affaissement du corps en fonction d'une masse ajoutee,
          pour plusieurs k_p ; on retrouve k_p par regression. -> results/ident_kp.json
"""
from robot.robot_config import KP as KP_REEL
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
import mujoco
from simulation import sim
from fitness import fitness, fitness_v3
from gait import gait_v3
from optim import ga
from analysis.style import C, INK, INK2, W
from robot.robot_config import FIGS, MODEL_PATH, RESULTS

URDF = MODEL_PATH
_E = {}
LOW3 = gait_v3.LOW.copy(); LOW3[7] = 0.010
HIGH3 = gait_v3.HIGH.copy(); HIGH3[3] = 0.120


def _init():
    e = fitness_v3.EvaluatorV3(sim.Simulator(URDF, timestep=0.004, kp=KP_REEL))
    e.check_collision = True
    _E["e"] = e
    _E["e0"] = fitness_v3.EvaluatorV3(sim.Simulator(URDF, timestep=0.004, kp=KP_REEL))


def f_fixed(x, envs):
    return _E["e"](x, envs)


def _test(a):
    x, env = a
    r = _E["e0"].run(np.asarray(x), env, apriori=False)
    return dict(v=1000 * r["dx"] / r["duration"], viol=r["viol_detail"], fell=bool(r["fell"]))


def price():
    from campaigns.validate_g1 import APRIORI
    _, test = fitness_v3.env_sets()
    out = []
    pool = Pool(2, initializer=_init)
    for ms in (0.005, 0.010, 0.015, 0.020, 0.025):
        enc = ga.Encoding("v3")
        enc.low, enc.high = LOW3.copy(), HIGH3.copy()
        enc.low[7] = ms - 1e-6
        enc.high[7] = ms + 1e-6
        x0 = gait_v3.BASE.copy(); x0[7] = ms
        hs = []
        for seed in (0,):
            h = ga.cmaes(f_fixed, enc, enc.encode(x0), gens=20, seed=seed, pool=pool)
            hs.append(h)
        best = max(hs, key=lambda h: h[-1]["best"])
        xb = np.asarray(best[-1]["best_x"])
        ap = _E.get("e") or None
        res = pool.map(_test, [(xb.tolist(), e) for e in test])
        # contraintes a priori (independantes du monde) recalculees une fois
        e = fitness_v3.EvaluatorV3(sim.Simulator(URDF, timestep=0.004, kp=KP_REEL)); e.check_collision = True
        nom = e.run(xb, None, apriori=True)
        ap_ok = not any(k in APRIORI for k in nom["viol_detail"])
        feas = [ap_ok and all(k in APRIORI for k in r["viol"]) for r in res]
        row = dict(mstar=ms, F=float(best[-1]["best"]), x=xb.tolist(), v_nom=1000 * nom["dx"] / nom["duration"],
                   nom_viol=nom["viol_detail"], marge_stat=float(nom["marge_stat"] * 1000), acc_max=float(nom["acc_max"]),
                   qd_max=float(nom["qd_max"]), test_feas=float(np.mean(feas)),
                   test_v_med=float(np.median([0 if r["fell"] else r["v"] for r in res])),
                   test_v_p10=float(np.percentile([0 if r["fell"] else r["v"] for r in res], 10)),
                   test_viol={k: int(sum(k in r["viol"] for r in res)) for k in set().union(*[r["viol"].keys() for r in res])})
        out.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "x"}, flush=True)
        json.dump(out, open(RESULTS / "prix_marge.json", "w"), indent=1)
    pool.close()
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.4))
    ms = [1000 * r["mstar"] for r in out]
    ax[0].plot(ms, [r["v_nom"] for r in out], "o-", color=C[0], label="nominal")
    ax[0].plot(ms, [r["test_v_med"] for r in out], "s--", color=C[1], label="médiane test")
    ax[0].set_xlabel("marge visée $m^\\star$ (mm)"); ax[0].set_ylabel("vitesse (mm/s)"); ax[0].legend(fontsize=7)
    ax[1].plot(ms, [100 * r["test_feas"] for r in out], "o-", color=C[2])
    ax[1].set_xlabel("marge visée $m^\\star$ (mm)"); ax[1].set_ylabel("mondes de test faisables (%)")
    ax[1].set_ylim(0, 105)
    fig.tight_layout(); fig.savefig(FIGS / "prix_marge.pdf"); plt.close(fig)


def _sob(x):
    r = _E["e0"].run(np.asarray(x), None, apriori=False)
    return 1000 * r["dx"] / r["duration"], r["clear_min_mm"], r["slip_ratio"]


def sobol(N=32):
    from SALib.sample import sobol as ss
    from SALib.analyze import sobol as sa
    prob = dict(num_vars=9, names=gait_v3.NAMES, bounds=[[LOW3[i], HIGH3[i]] for i in range(9)])
    X = ss.sample(prob, N, calc_second_order=False, seed=11)
    with Pool(2, initializer=_init) as p:
        Y = np.array(p.map(_sob, [x.tolist() for x in X], chunksize=8))
    out = {}
    for j, nm in enumerate(("vitesse", "lever_min", "glissement")):
        y = Y[:, j]
        S = sa.analyze(prob, y, calc_second_order=False, seed=11)
        out[nm] = dict(S1=S["S1"].tolist(), ST=S["ST"].tolist(), S1_conf=S["S1_conf"].tolist(), ST_conf=S["ST_conf"].tolist())
        print(nm, "ST", np.round(S["ST"], 2), "S1", np.round(S["S1"], 2), flush=True)
    out["n_sims"] = int(len(X))
    json.dump(out, open(RESULTS / "sobol_v3.json", "w"), indent=1)
    lab = ["$T$", "$\\beta$", "$u_L$", "$A$", "$h$", "$\\Delta H$", "$\\Delta R$", "$m^\\star$", "$\\kappa$"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), sharey=True)
    for ax, nm, tt in zip(axes, ("vitesse", "lever_min"), ("vitesse", "lever minimal")):
        st, s1 = np.array(out[nm]["ST"]), np.array(out[nm]["S1"])
        y = np.arange(9)
        ax.barh(y + 0.2, np.clip(st, 0, None), height=0.38, color=C[0], label="total $S_T$")
        ax.barh(y - 0.2, np.clip(s1, 0, None), height=0.38, color=C[1], label="premier ordre $S_1$")
        ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_title(tt, fontsize=9); ax.invert_yaxis()
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIGS / "sobol_v3.pdf"); plt.close(fig)


def ident():
    out = []
    for kp in (10, 15, 30, 60):
        s = sim.Simulator(URDF, timestep=0.002, kp=kp)
        m, d = s.model, s.data
        bid = m.body("base_link").id
        m0 = m.body_mass[bid]
        rest = s.rest_feet_body()
        hs = []
        for add in (0.0, 0.25, 0.5, 0.75, 1.0):
            m.body_mass[bid] = m0 + add
            r = s.evaluate(lambda t: np.repeat(rest[None], np.size(t), 0), 3.0, record=True)
            hs.append((add, float(r["log"][-50:, 3].mean())))
        m.body_mass[bid] = m0
        loads = np.array([a for a, _ in hs]) * 9.81 / 4          # N par pied
        z = np.array([h for _, h in hs])
        slope = np.polyfit(loads, z, 1)[0]                          # m/N (negatif)
        r_h, l3c = 0.11374, 0.04446
        kp_est = (r_h ** 2 + l3c ** 2) / (-slope)
        out.append(dict(kp=kp, cz_mm_par_N=-slope * 1000, kp_estime=kp_est, hauteurs_mm=[1000 * h for h in z]))
        print(out[-1], flush=True)
    json.dump(out, open(RESULTS / "ident_kp.json", "w"), indent=1)


if __name__ == "__main__":
    {"price": price, "sobol": sobol, "ident": ident}[sys.argv[1]]()
