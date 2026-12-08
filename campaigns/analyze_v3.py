"""
Analyse du document 2 : revalidation, robustesse, raideur des servos, obstacle, paysage, sensibilite,
[famille : campaigns (lancer les calculs)]
ablations, et comparaison avec les recettes V1 / V2 / V2.1 du document 1.
Usage : python -m campaigns.analyze_v3 <etape>
"""
from robot.robot_config import KP as KP_REEL
import glob, json, os, pickle, re, sys
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulation import sim
from gait import gait, gait_v3
from fitness import fitness, fitness_v3
from robot import robot_config as rc
from analysis.style import C, INK, INK2, W
from analysis.figures_static import phases_v1, phases_v2, margin_series
from robot.robot_config import FIGS, MODEL_PATH, RESULTS

URDF = MODEL_PATH
TEST_ENVS = [fitness.sample_env(np.random.default_rng(12345)) for _ in range(1)]  # remplace ci-dessous
_rng = np.random.default_rng(12345)
TEST_ENVS = [fitness.sample_env(_rng) for _ in range(30)]
# bornes de la campagne F3 (celles de la recette recommandee)
LOW3, HIGH3 = gait_v3.LOW.copy(), gait_v3.HIGH.copy()
LOW3[7], HIGH3[3] = 0.010, 0.120
LAB = {"GA_encadrants": "GA des encadrants", "GA_ameliore": "GA amélioré", "CMA_ES": "CMA-ES",
       "GA_ameliore_robuste": "GA amélioré (robuste)", "CMA_ES_robuste": "CMA-ES (robuste)"}
COL = {"GA_encadrants": C[1], "GA_ameliore": C[0], "CMA_ES": C[2], "GA_ameliore_robuste": C[0], "CMA_ES_robuste": C[2]}


def load(block):
    runs = {}
    for f in sorted(glob.glob(str(RESULTS / f"{block}_*_s*.pkl"))):
        m = re.match(rf"{block}_(.+)_s(\d+)\.pkl", os.path.basename(f))
        runs.setdefault(m.group(1), []).append(pickle.load(open(f, "rb")))
    return runs


# ------------------------------------------------------------------ recettes de comparaison (document 1)
def doc1_recipes():
    out = {"V1 exemple (encadrants)": ("v1", np.array(gait.V1_EXAMPLE), 15.0),
           "V2 marche 0": ("v2", np.array(gait.V2_EXAMPLE), 15.0)}
    def best(block, meth, key=lambda r: r["F"]):
        d = json.load(open(RESULTS / f"valid_{block}.json"))[meth]
        return np.array(max(d, key=key)["x"])
    out["V1 optimisée (doc. 1, E1)"] = ("v1", best("E1", "GA_ameliore"), 15.0)
    out["V2 optimisée (doc. 1, E2)"] = ("v2", best("E2", "GA_ameliore"), 15.0)
    d = json.load(open(RESULTS / "valid_E5.json"))["GA_ameliore_v21_kp15_plus"]
    out["V2.1 recommandée (doc. 1, E5)"] = ("v2", np.array(min(d, key=lambda r: r["slip"] / max(r["v"], 1e-3))["x"]), 15.0)
    return out


def v3_best(block, meth=None):
    """Meilleure recette V3 d'un bloc (par la note nominale revalidee si disponible)."""
    p = RESULTS / f"valid3_{block}.json"
    if os.path.exists(p):
        d = json.load(open(p))
        cands = [r for m, rs in d.items() if (meth is None or m == meth) for r in rs]
        cands = sorted(cands, key=lambda r: (r["rob_feas"], r["rob_v_med"]), reverse=True)
        return np.array(cands[0]["x"])
    runs = load(block)
    hs = [h for m, H in runs.items() if (meth is None or m == meth) for h in H]
    return np.array(max(hs, key=lambda h: h[-1]["best"])[-1]["best_x"])


def final_best():
    """Recette recommandee : meilleure de F3 (robuste, bornes reexaminees), sinon F2, sinon F1."""
    for b in ("F3", "F2", "F1"):
        if glob.glob(str(RESULTS / f"{b}_*.pkl")):
            return v3_best(b)


# ------------------------------------------------------------------ evaluation generique (toutes recettes)
_S = {}


def _sim(kp=KP_REEL, dt=0.004, obstacle=None):
    key = (kp, dt, obstacle)
    if key not in _S:
        s = sim.Simulator(URDF, timestep=dt, kp=kp, obstacle=obstacle)
        _S[key] = dict(sim=s, v3=fitness_v3.EvaluatorV3(s), v1=fitness.Evaluator(s, "v1"), v2=fitness.Evaluator(s, "v2"))
    return _S[key]


def eval_any(kind, x, env=None, kp=KP_REEL, dt=0.004, obstacle=None, duration=None, kappa_kp=None):
    """Mesures communes a toutes les recettes (memes definitions de glissement net et de lever reel)."""
    E = _sim(kp, dt, obstacle)
    env = env or fitness.NOMINAL_ENV
    if kind == "v3":
        ev = E["v3"]
        ev.set_env(env)
        P = ev.plan(x)
        traj, mask = P.traj(E["sim"]), P.swing_mask
        dur = duration or P.duration()
        settle_tab = True
    else:
        ev = E[kind]
        ev.set_env(env)
        traj, dur0 = ev.traj_and_duration(x)
        dur = duration or dur0
        mask = (lambda t: phases_v1(x, t) == 1) if kind == "v1" else (lambda t: phases_v2(x, t) == 1)
        settle_tab = False
    r = E["sim"].evaluate(traj, dur, env=env, record=True, settle_from_table=settle_tab, phase_mask=mask)
    L = r.pop("log")
    sw = mask(L[:, 0])
    cl = [(L[sw[:, k], 7 + k].max() - E["sim"].geo.foot_r) * 1000 if sw[:, k].any() else 0.0 for k in range(4)]
    dist = max(abs(r["dx"]), 1e-3)
    return dict(v=1000 * r["speed"], clear=float(np.mean(cl)), clear_min=float(np.min(cl)),
                slip=float(r["slip_net"] / dist), fell=bool(r["fell"]), sat=float(r["sat"]), cot=float(r["cot"]),
                tilt=float(np.degrees(r["tilt_rms"])), dy=1000 * float(r["dy"]), dx=float(r["dx"]),
                power=float(r["energy"] / dur))


def _job(a):
    kind, x, env, kp, dt, obstacle, duration = a
    return eval_any(kind, np.asarray(x), env, kp, dt, obstacle, duration)


def pmap(jobs):
    with Pool(2) as p:
        return p.map(_job, jobs)


def feasible(m):
    """Memes seuils que la fitness V3 (mesures simulees)."""
    return (not m["fell"]) and m["clear_min"] >= 1000 * fitness_v3.CLEAR_MIN and m["slip"] <= fitness_v3.SLIP_MAX \
        and m["sat"] <= fitness_v3.SAT_MAX


# ------------------------------------------------------------------ etapes
def step_validate(block):
    runs = load(block)
    jobs, keys = [], []
    for meth, hs in runs.items():
        for i, h in enumerate(hs):
            x = np.asarray(h[-1]["best_x"], float)
            jobs.append(("v3", x, None, 15.0, 0.002, None, None))
            keys.append((meth, i, "nom", x))
            for e in TEST_ENVS:
                jobs.append(("v3", x, e, 15.0, 0.004, None, None))
                keys.append((meth, i, "env", x))
    res = pmap(jobs)
    out = {}
    for (meth, i, kind, x), r in zip(keys, res):
        d = out.setdefault(meth, {}).setdefault(i, dict(x=x.tolist(), env=[]))
        if kind == "nom":
            d["nom"] = r
        else:
            d["env"].append(r)
    E = _sim()
    final = {}
    for meth, dd in out.items():
        final[meth] = []
        for i, d in sorted(dd.items()):
            P = E["v3"].plan(np.array(d["x"]))
            ap = P.a_priori(E["sim"], zc=E["v3"].zc)
            envs = d["env"]
            final[meth].append(dict(x=d["x"], nom=d["nom"], feas_nom=feasible(d["nom"]),
                                    rob_feas=float(np.mean([feasible(m) for m in envs])),
                                    rob_fall=float(np.mean([m["fell"] for m in envs])),
                                    rob_v_med=float(np.median([0 if m["fell"] else m["v"] for m in envs])),
                                    rob_v_p10=float(np.percentile([0 if m["fell"] else m["v"] for m in envs], 10)),
                                    rob_clear_med=float(np.median([m["clear_min"] for m in envs])),
                                    rob_slip_med=float(np.median([m["slip"] for m in envs])),
                                    marge_stat=ap["marge_stat"] * 1000, marge_zmp=ap["marge_zmp"] * 1000,
                                    acc_max=ap["acc_max"], qd_max=ap["qd_max"], v_ideal=ap["v_ideal"] * 1000,
                                    F_max=ap["F_max"]))
    json.dump(final, open(RESULTS / f"valid3_{block}.json", "w"), indent=1)
    for meth, rs in final.items():
        print(meth, [(round(r["nom"]["v"], 1), round(r["nom"]["clear_min"], 1), round(r["nom"]["slip"], 2),
                      round(r["rob_feas"], 2), round(r["rob_v_med"], 1)) for r in rs])


def step_compare():
    """Toutes les recettes (doc. 1 + V3) sous les MEMES mesures : nominal + 30 environnements."""
    recs = doc1_recipes()
    recs["V3 marche 0"] = ("v3", gait_v3.BASE, 15.0)
    for b, lab in (("F1", "V3 optimisée (F1, nominale)"), ("F2", "V3 optimisée (F2, robuste)"),
                   ("F3", "V3 recommandée (F3)")):
        if glob.glob(str(RESULTS / f"{b}_*.pkl")):
            recs[lab] = ("v3", v3_best(b), 15.0)
    jobs, keys = [], []
    for name, (kind, x, kp) in recs.items():
        jobs.append((kind, x, None, kp, 0.002, None, None))
        keys.append((name, "nom"))
        for e in TEST_ENVS:
            jobs.append((kind, x, e, kp, 0.004, None, None))
            keys.append((name, "env"))
    res = pmap(jobs)
    out = {}
    for (name, k), r in zip(keys, res):
        d = out.setdefault(name, dict(kind=recs[name][0], x=np.asarray(recs[name][1]).tolist(), env=[]))
        if k == "nom":
            d["nom"] = r
        else:
            d["env"].append(r)
    for name, d in out.items():
        envs = d["env"]
        d["rob"] = dict(feas=float(np.mean([feasible(m) for m in envs])), fall=float(np.mean([m["fell"] for m in envs])),
                        v_med=float(np.median([0 if m["fell"] else m["v"] for m in envs])),
                        v_p10=float(np.percentile([0 if m["fell"] else m["v"] for m in envs], 10)),
                        clear_med=float(np.median([m["clear_min"] for m in envs])),
                        slip_med=float(np.median([m["slip"] for m in envs])))
        d.pop("env")
        print(f"{name:34s} v {d['nom']['v']:6.1f} clear {d['nom']['clear_min']:5.1f} slip {d['nom']['slip']:5.2f} "
              f"sat {d['nom']['sat']:.2f} cot {d['nom']['cot']:.2f} | feas {d['rob']['feas']:.2f} v_med {d['rob']['v_med']:.1f} "
              f"p10 {d['rob']['v_p10']:.1f} clear {d['rob']['clear_med']:.1f} slip {d['rob']['slip_med']:.2f}")
    json.dump(out, open(RESULTS / "compare_doc2.json", "w"), indent=1)


def step_kp():
    """Sensibilite a la raideur reelle des servos ; pour la V3, on ne reregle QUE kappa."""
    recs = {k: v for k, v in doc1_recipes().items() if "exemple" not in k and "marche 0" not in k}
    xb = final_best()
    recs["V3 recommandée"] = ("v3", xb, 15.0)
    kps = [7.5, 10.0, 15.0, 22.5, 30.0, 45.0, 60.0]
    jobs, keys = [], []
    for name, (kind, x, _) in recs.items():
        for kp in kps:
            jobs.append((kind, x, None, kp, 0.004, None, None))
            keys.append((name, kp, None))
    kappas = np.round(np.arange(0.0, 1.61, 0.1), 2)
    for kp in kps:
        for ka in kappas:
            x = xb.copy()
            x[8] = ka
            jobs.append(("v3", x, None, kp, 0.004, None, None))
            keys.append(("V3 kappa", kp, float(ka)))
    res = pmap(jobs)
    out = {}
    for (name, kp, ka), r in zip(keys, res):
        out.setdefault(name, []).append(dict(kp=kp, kappa=ka, **r))
    # meilleur kappa par kp (faisable, vitesse max)
    best = []
    for kp in kps:
        cand = [r for r in out["V3 kappa"] if r["kp"] == kp]
        fe = [r for r in cand if feasible(r)]
        r = max(fe, key=lambda r: r["v"]) if fe else max(cand, key=lambda r: r["clear_min"])
        best.append(dict(kp=kp, kappa=r["kappa"], v=r["v"], clear_min=r["clear_min"], slip=r["slip"], feas=feasible(r)))
    out["V3 kappa reregle"] = best
    json.dump(out, open(RESULTS / "kp_doc2.json", "w"), indent=1)
    for b in best:
        print(b)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7))
    cols = [C[6], C[1], C[2], C[0]]
    for (name, col) in zip([n for n in recs if n != "V3 recommandée"] + ["V3 recommandée"], [C[6], C[1], C[4], C[0]]):
        rs = out[name]
        axes[0].plot(kps, [r["clear_min"] for r in rs], "-o", ms=3, color=col, label=name)
        axes[1].plot(kps, [r["slip"] for r in rs], "-o", ms=3, color=col)
    axes[0].plot(kps, [b["clear_min"] for b in best], "--s", ms=3, color=C[0], label="V3, seul κ réréglé")
    axes[1].plot(kps, [b["slip"] for b in best], "--s", ms=3, color=C[0])
    axes[0].axhline(1000 * fitness_v3.CLEAR_MIN, color=C[7], lw=1, ls=":")
    axes[1].axhline(fitness_v3.SLIP_MAX, color=C[7], lw=1, ls=":")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(kps)
        ax.set_xticklabels([str(k).rstrip("0").rstrip(".") for k in kps])
        ax.set_xlabel("raideur réelle des servos k_p (N·m/rad)")
    axes[0].set_ylabel("lever réel minimal (mm)")
    axes[1].set_ylabel("glissement net (m par m)")
    axes[1].set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIGS / "v3_raideur.pdf")
    plt.close(fig)


def step_obstacle():
    recs = {k: v for k, v in doc1_recipes().items() if "exemple" not in k and "marche 0" not in k}
    xb = final_best()
    recs["V3 recommandée"] = ("v3", xb, 15.0)
    heights = [0.0, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035]
    envs = [None] + TEST_ENVS[:5]
    jobs, keys = [], []
    for name, (kind, x, _) in recs.items():
        for hb in heights:
            for e in envs:
                ob = (hb, 0.235, 0.02) if hb > 0 else None
                jobs.append((kind, x, e, 15.0, 0.004, ob, 30.0))
                keys.append((name, hb))
    res = pmap(jobs)
    out = {}
    for (name, hb), r in zip(keys, res):
        out.setdefault(name, {}).setdefault(str(hb), []).append(r["dx"] >= 0.48 and not r["fell"])
    summ = {n: {h: float(np.mean(v)) for h, v in d.items()} for n, d in out.items()}
    json.dump(summ, open(RESULTS / "obstacle_doc2.json", "w"), indent=1)
    for n, d in summ.items():
        print(n, d)
    fig, ax = plt.subplots(figsize=(W, 2.4))
    for (name, col) in zip(summ, [C[6], C[1], C[4], C[0]]):
        ax.plot([1000 * h for h in heights], [100 * summ[name][str(h)] for h in heights], "-o", ms=4, color=col, label=name)
    ax.set_xlabel("hauteur de la baguette (mm)")
    ax.set_ylabel("franchissement (%)")
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(FIGS / "v3_obstacle.pdf")
    plt.close(fig)


def step_landscape():
    xb = final_best()
    pairs = [(0, 1, "T (s)", "β"), (3, 4, "A (mm)", "h (mm)"), (7, 8, "m* (mm)", "κ")]
    n = 11
    out = {}
    jobs, keys = [], []
    for (i, j, li, lj) in pairs:
        gi = np.linspace(gait_v3.LOW[i], HIGH3[i], n)
        gj = np.linspace(gait_v3.LOW[j], HIGH3[j], n)
        for a in gi:
            for b in gj:
                x = xb.copy()
                x[i], x[j] = a, b
                jobs.append(("v3", x, None, 15.0, 0.004, None, None))
                keys.append(((i, j), a, b))
    res = pmap(jobs)
    E = _sim()
    for ((i, j), a, b), r in zip(keys, res):
        x = xb.copy()
        x[i], x[j] = a, b
        ap = E["v3"].plan(x).a_priori(E["sim"], n=200, zc=E["v3"].zc)
        ok_ap = ap["qd_max"] <= fitness_v3.QD_FRAC * rc.OMEGA_MAX and ap["acc_max"] <= fitness_v3.ACC_MAX \
            and ap["marge_zmp"] >= fitness_v3.ZMP_MIN
        out.setdefault(f"{i}_{j}", []).append(dict(a=a, b=b, v=r["v"], feas=feasible(r) and ok_ap, clear=r["clear_min"],
                                                    slip=r["slip"], ap_ok=ok_ap))
    json.dump(out, open(RESULTS / "landscape_doc2.json", "w"), indent=1)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3))
    scale = {0: 1, 1: 1, 3: 1000, 4: 1000, 7: 1000, 8: 1}
    for ax, (i, j, li, lj) in zip(axes, pairs):
        d = out[f"{i}_{j}"]
        A = np.array([[r["v"] if r["feas"] else np.nan for r in d[k * n:(k + 1) * n]] for k in range(n)])
        gi = np.linspace(gait_v3.LOW[i], HIGH3[i], n) * scale[i]
        gj = np.linspace(gait_v3.LOW[j], HIGH3[j], n) * scale[j]
        im = ax.pcolormesh(gi, gj, A.T, shading="nearest", cmap="Blues", vmin=0)
        ax.plot(xb[i] * scale[i], xb[j] * scale[j], "*", color=C[7], ms=9)
        ax.set_xlabel(li)
        ax.set_ylabel(lj)
        ax.grid(False)
        ax.set_facecolor("#f3d9cf")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("v (mm/s), faisables")
    fig.savefig(FIGS / "v3_paysage.pdf", bbox_inches="tight")
    plt.close(fig)
    for k, d in out.items():
        print(k, "faisables", sum(r["feas"] for r in d), "/", len(d), "vmax", max([r["v"] for r in d if r["feas"]] or [0]))


def step_sensitivity_ablation():
    xb = final_best()
    envs = [None] + TEST_ENVS[:9]
    jobs, keys = [], []
    for g in range(9):
        for sgn in (-1, 1):
            x = xb.copy()
            x[g] = np.clip(x[g] + sgn * 0.1 * (HIGH3[g] - LOW3[g]), LOW3[g], HIGH3[g])
            for e in envs:
                jobs.append(("v3", x, e, 15.0, 0.004, None, None))
                keys.append(("sens", g, sgn))
    for e in envs:
        jobs.append(("v3", xb, e, 15.0, 0.004, None, None))
        keys.append(("sens", -1, 0))
    res = pmap(jobs)
    agg = {}
    for (k, g, sgn), r in zip(keys, res):
        agg.setdefault((g, sgn), []).append(r)
    base = agg[(-1, 0)]
    vb = np.mean([r["v"] for r in base])
    sens = []
    for g in range(9):
        row = dict(gene=gait_v3.NAMES[g])
        for sgn in (-1, 1):
            rs = agg[(g, sgn)]
            row[f"dv{sgn}"] = float(np.mean([r["v"] for r in rs]) - vb)
            row[f"feas{sgn}"] = float(np.mean([feasible(r) for r in rs]))
        sens.append(row)
    # ablations des mecanismes
    abl = {}
    E = _sim()
    for name, kw in (("complète", {}), ("sans déplacement du corps", dict(use_shift=False)),
                     ("sans compensation", dict(use_comp=False)), ("sans décollage vertical", dict(a_lift=0.0)),
                     ("sans déplacement ni compensation", dict(use_shift=False, use_comp=False))):
        rs = []
        for e in envs:
            ev = E["v3"]
            ev.set_env(e or fitness.NOMINAL_ENV)
            P = ev.plan(xb, **kw)
            r = E["sim"].evaluate(P.traj(E["sim"]), P.duration(), env=e or fitness.NOMINAL_ENV, record=True,
                                  settle_from_table=True, phase_mask=P.swing_mask)
            L = r.pop("log")
            sw = P.swing_mask(L[:, 0])
            cl = min((L[sw[:, k], 7 + k].max() - E["sim"].geo.foot_r) * 1000 for k in range(4))
            m = dict(v=1000 * r["speed"], clear_min=cl, slip=r["slip_net"] / max(abs(r["dx"]), 1e-3), fell=r["fell"],
                     sat=r["sat"])
            rs.append(m)
        ap = P.a_priori(E["sim"], zc=E["v3"].zc)
        abl[name] = dict(v=float(np.mean([m["v"] for m in rs])), clear_min=float(np.median([m["clear_min"] for m in rs])),
                         slip=float(np.median([m["slip"] for m in rs])), feas=float(np.mean([feasible(m) for m in rs])),
                         marge=ap["marge_stat"] * 1000)
    json.dump(dict(base_v=vb, sens=sens, ablation=abl), open(RESULTS / "sens_abl_doc2.json", "w"), indent=1)
    print(json.dumps(dict(base_v=vb, ablation=abl), indent=1))
    for s in sens:
        print(s)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    yy = np.arange(9)
    ax.barh(yy - 0.18, [s["dv-1"] for s in sens], 0.34, color=C[1], label="gène −10 % de sa plage")
    ax.barh(yy + 0.18, [s["dv1"] for s in sens], 0.34, color=C[0], label="gène +10 % de sa plage")
    for k, s in enumerate(sens):
        for sgn, off in ((-1, -0.18), (1, 0.18)):
            if s[f"feas{sgn}"] < 0.5:
                ax.text(0, k + off, "  infaisable", fontsize=6, va="center", color=C[7])
    ax.set_yticks(yy)
    ax.set_yticklabels(["T", "β", "u_L", "A", "h", "dH", "dR", "m*", "κ"])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("variation de vitesse moyenne (mm/s), 10 environnements")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(FIGS / "v3_sensibilite.pdf")
    plt.close(fig)


def _mode_job(a):
    x, mode, env = a
    E = _sim(15.0, 0.004)
    ev = E["v3"]
    ev.set_env(env or fitness.NOMINAL_ENV)
    P = ev.plan(np.asarray(x), mode=mode)
    r = E["sim"].evaluate(P.traj(E["sim"]), P.duration(), env=env or fitness.NOMINAL_ENV, record=True,
                          settle_from_table=True, phase_mask=P.swing_mask)
    L = r.pop("log")
    sw = P.swing_mask(L[:, 0])
    cl = min((L[sw[:, k], 7 + k].max() - E["sim"].geo.foot_r) * 1000 for k in range(4))
    travel = abs(r["dx"]) if mode != "rotation" else abs(r["dyaw"]) * P.R_foot
    ap = P.a_priori(E["sim"], zc=ev.zc)
    return dict(mode=mode, v=1000 * r["dx"] / r["duration"], vy=1000 * r["dy"] / r["duration"],
                yaw_rate=float(np.degrees(r["dyaw"]) / r["duration"]), clear_min=cl,
                slip=r["slip_net"] / max(travel, 1e-3), fell=bool(r["fell"]), sat=r["sat"],
                ideal=float(1000 * abs(P.A) / (P.beta * P.T)) if mode != "rotation" else float(np.degrees(P.Gamma) / (P.beta * P.T)),
                marge=ap["marge_stat"] * 1000, acc=ap["acc_max"])


def step_modes():
    xb = final_best()
    envs = [None] + TEST_ENVS[:9]
    jobs = [(xb, m, e) for m in ("avant", "arriere", "rotation") for e in envs]
    with Pool(2) as p:
        res = p.map(_mode_job, jobs)
    out = {}
    for r in res:
        out.setdefault(r["mode"], []).append(r)
    summ = {}
    for m, rs in out.items():
        nom = rs[0]
        summ[m] = dict(nominal=nom, feas=float(np.mean([(not r["fell"]) and r["clear_min"] >= 12 and r["slip"] <= 0.5 for r in rs])),
                       v_med=float(np.median([r["v"] for r in rs])), yaw_med=float(np.median([r["yaw_rate"] for r in rs])),
                       clear_med=float(np.median([r["clear_min"] for r in rs])), slip_med=float(np.median([r["slip"] for r in rs])))
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ[m].items() if k != "nominal"},
              {k: (round(v, 2) if isinstance(v, float) else v) for k, v in nom.items()})
    json.dump(dict(x=np.asarray(xb).tolist(), modes=summ), open(RESULTS / "modes_doc2.json", "w"), indent=1)


def step_curves():
    for block in ("F1", "F2"):
        runs = load(block)
        if not runs:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [3, 2]})
        for meth, hs in runs.items():
            ev = np.median([[h["nevals"] for h in hist] for hist in hs], 0)
            best = np.array([[h["best"] for h in hist] for hist in hs])
            best = np.where(best < -500, np.nan, best)
            axes[0].plot(ev, np.nanmedian(best, 0), color=COL[meth], label=LAB[meth])
            axes[0].fill_between(ev, np.nanmin(best, 0), np.nanmax(best, 0), color=COL[meth], alpha=0.15, lw=0)
            feas = np.array([[1 - h["falls"] / 24 for h in hist] for hist in hs])
            axes[1].plot(ev, np.median(feas, 0) * 100, color=COL[meth])
        axes[0].set_xlabel("simulations")
        axes[0].set_ylabel("meilleure note (recettes faisables)")
        axes[1].set_xlabel("simulations")
        axes[1].set_ylabel("population faisable (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(FIGS / f"v3_convergence_{block}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "validate":
        step_validate(sys.argv[2])
    elif st == "compare":
        step_compare()
    elif st == "kp":
        step_kp()
    elif st == "obstacle":
        step_obstacle()
    elif st == "landscape":
        step_landscape()
    elif st == "sens":
        step_sensitivity_ablation()
    elif st == "curves":
        step_curves()
    elif st == "modes":
        step_modes()
