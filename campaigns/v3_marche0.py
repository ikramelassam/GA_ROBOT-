"""Marche 0 de la V3 et ablations mecanisme par mecanisme (environnement nominal, pas de 2 ms).
[famille : campaigns (lancer les calculs)]"""
import json, numpy as np
from simulation import sim
from gait import gait, gait_v3
from fitness import fitness_v3
from campaigns.analyze_v3 import eval_any
from robot.robot_config import MODEL_PATH, RESULTS
S = sim.Simulator(MODEL_PATH, timestep=0.002)
ev = fitness_v3.EvaluatorV3(S)
rows = []
def run(name, x, **kw):
    P = ev.plan(x, **kw)
    r = ev.run(x, plan=P)
    rows.append(dict(nom=name, v=1000*r["speed"], v_ideal=1000*r["v_ideal"], clear=r["clear_mm"], clear_min=r["clear_min_mm"],
                     slip=r["slip_ratio"], sat=r["sat"], marge=1000*r["marge_stat"], zmp=1000*r["marge_zmp"], acc=r["acc_max"],
                     qd=r["qd_max"], cot=r["cot"], tilt=float(np.degrees(r["tilt_rms"])), F=r["F"], viol=r["viol_detail"],
                     power=r["energy"]/r["duration"]))
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()})
x0 = gait_v3.BASE
run("V3 marche 0 (complète)", x0)
run("sans déplacement du corps", x0, use_shift=False)
run("sans compensation de souplesse", x0, use_comp=False)
run("sans les deux", x0, use_shift=False, use_comp=False)
run("sans décollage vertical", x0, a_lift=0.0)
x1 = gait_v3.BASE_LENTE.copy()     # T = 4 s, beta = 0,88
run("marche 0 lente (T = 4 s, β = 0,88)", x1)
for kap in (0.0, 0.5, 0.8, 1.0, 1.2):
    x2 = x1.copy(); x2[8] = kap
    run(f"lente, κ = {kap}", x2)
# references document 1, memes mesures
for name, kind, x in (("V1 exemple (encadrants)", "v1", gait.V1_EXAMPLE), ("V2 marche 0", "v2", gait.V2_EXAMPLE)):
    m = eval_any(kind, x, dt=0.002)
    rows.append(dict(nom=name, v=m["v"], clear=m["clear"], clear_min=m["clear_min"], slip=m["slip"], sat=m["sat"], cot=m["cot"],
                     tilt=m["tilt"], power=m["power"]))
    print(rows[-1])
json.dump(rows, open(RESULTS / "v3_marche0.json", "w"), indent=1, default=float)
