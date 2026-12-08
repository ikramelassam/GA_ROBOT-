"""
ANCIEN test de reception d'un URDF, ecrit pour le modele provisoire (longueurs L1-L3, IK a la main) :
sur le vrai robot plusieurs tests echouent, c'est attendu. Pour le vrai robot : python -m robot.verifier_modele
[famille : legacy (modele provisoire, ne pas simuler)]
Usage : python -m legacy.verify_urdf chemin/vers/robot.urdf
Chaque test affiche OK / ECHEC avec la valeur mesuree.
"""
import sys
import numpy as np
import mujoco
from simulation import sim
from legacy import robot_provisoire as rc      # hauteur de repos du modele PROVISOIRE
from robot.robot_config import MODEL_PATH


def check(name, ok, detail):
    print(f"[{'OK   ' if ok else 'ECHEC'}] {name:<48s} {detail}")
    return ok


def main(path):
    S = sim.Simulator(path, timestep=0.002)
    m, d = S.model, S.data
    allok = True
    # 1. masse totale et unites
    M = S.total_mass()
    allok &= check("Masse totale plausible (2,5 a 5 kg)", 2.5 <= M <= 5.0, f"{M:.3f} kg")
    mujoco.mj_forward(m, d)
    pts = d.geom_xpos[[g for g in range(m.ngeom) if g != S.floor]]
    span = np.ptp(pts[:, :2], axis=0)
    allok &= check("Envergure plausible (unites en metres)", np.all(span < 0.6) and np.all(span > 0.1),
                   f"{span.round(3)} m")
    # 2. articulations attendues
    for k in range(4):
        L = S.geo.L[k]
        allok &= check(f"Patte {k+1} : longueurs lues dans le modele", all(0.01 < x < 0.3 for x in L),
                       f"L1={L[0]*1000:.1f} L2={L[1]*1000:.1f} L3={L[2]*1000:.1f} mm, lacet={np.degrees(S.geo.yaw[k]):.1f} deg")
    # 3. coherence IK / cinematique directe MuJoCo
    rng = np.random.default_rng(0)
    rest = S.rest_feet_body()
    errs = []
    for _ in range(50):
        feet = rest + rng.uniform(-0.03, 0.03, (4, 3))
        q, unreach = S.joint_targets(feet)
        mujoco.mj_resetData(m, d)
        for k in range(4):
            for j in range(3):
                d.qpos[S.geo.qadr[k][j]] = q[k, j]
        mujoco.mj_kinematics(m, d)
        for k in range(4):
            errs.append(np.linalg.norm(d.geom_xpos[S.geo.foot_geom[k]] - d.qpos[0:3] - feet[k]))
    e = max(errs)
    allok &= check("IK du code = cinematique MuJoCo (pieds)", e < 1e-6, f"erreur max {e*1000:.2e} mm")
    # 4. sens des axes : +q2 doit lever le pied, +q1 doit tourner le pied dans le sens trigo
    for k in range(4):
        mujoco.mj_resetData(m, d)
        q0, _ = S.joint_targets(rest)
        for j in range(3):
            d.qpos[S.geo.qadr[k][j]] = q0[k, j]
        mujoco.mj_kinematics(m, d)
        p0 = d.geom_xpos[S.geo.foot_geom[k]].copy()
        d.qpos[S.geo.qadr[k][1]] += 0.1
        mujoco.mj_kinematics(m, d)
        dz = d.geom_xpos[S.geo.foot_geom[k]][2] - p0[2]
        allok &= check(f"Patte {k+1} : +q2 leve le pied", dz > 0, f"dz = {dz*1000:+.1f} mm")
    # 5. posture de repos tenue 10 s
    mujoco.mj_resetData(m, d)
    r = S.evaluate(lambda t: np.repeat(rest[None], np.size(t), 0), 10.0, record=True)
    drift = np.hypot(r["dx"], r["dy"])
    allok &= check("Repos tenu 10 s sans chute", not r["fell"], f"chute={r['fell']}")
    allok &= check("Derive au repos < 5 mm", drift < 0.005, f"{drift*1000:.2f} mm")
    zt = r["log"][-1, 3]
    allok &= check("Hauteur du corps au repos coherente", abs(zt - rc.BODY_HEIGHT_REST) < 0.02,
                   f"{zt*1000:.1f} mm (commande {rc.BODY_HEIGHT_REST*1000:.1f} mm)")
    allok &= check("Couple de maintien < 70 % du max", r["sat"] < 0.7, f"{r['sat']*100:.0f} %")
    print("\nBILAN :", "URDF ACCEPTE" if allok else "URDF A CORRIGER")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else MODEL_PATH)
