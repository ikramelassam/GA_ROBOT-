"""Verification du modele reel (SPIDER.xml) avant toute campagne.   Usage : python -m robot.verifier_modele [chemin.xml]
[famille : robot (configuration et cinematique)]
Controle : (1) la chaine FK maison = MuJoCo ; (2) masses ; (3) butees ; (4) posture de repos : atteignable, couples statiques ;
(5) le robot tient debout 2 s en boucle ouverte."""
import sys
import numpy as np, mujoco
from robot import robot_config as rc
from robot import robot_real as rr
from simulation import sim

path = sys.argv[1] if len(sys.argv) > 1 else rc.MODEL_PATH
S = sim.Simulator(path, timestep=0.002)
m, d = S.model, S.data
print(f"Modele : {path}   corps={m.nbody}  articulations={m.njnt}  actionneurs={m.nu}")
print(f"Masse totale {S.total_mass():.3f} kg ; corps {m.body_mass[m.body('base_link').id]:.3f} kg")
print(f"(1) ecart FK maison / MuJoCo : {rr.fk_check(m):.2e} m   (doit etre < 1e-6)")
for k in (1, 2, 3, 4):
    c = S.geo.chain[k - 1]
    print(f"    patte code {k} = patte reelle {rr.CODE_TO_REAL[k]} : hanche {np.round(c.c1, 3)}  lacet {np.degrees(c.yaw):+.0f} deg  "
          f"butees coxa/femur/tibia = {np.round(np.degrees(c.lo)).astype(int)} .. {np.round(np.degrees(c.hi)).astype(int)} deg")
rest = S.rest_feet_body()
q, un = S.joint_targets(rest)
print(f"(4) posture de repos REST_Q={rc.REST_Q} : pieds atteignables={un == 0} ; hauteur du corps = {-rest[:, 2].mean() + rc.FOOT_RADIUS:.3f} m")
W = S.total_mass() * 9.81
for k in range(4):
    _, J = S.geo.chain[k].jac(q[k])
    tau = np.abs(J[2, :]) * W / 3
    print(f"    patte {k + 1} : couple statique si 3 pattes portent = {np.round(tau, 2)} N.m (limite {rc.TAU_MAX})")
# (5) tenue debout
mujoco.mj_resetData(m, d)
for k in range(4):
    for j in range(3):
        d.qpos[S.geo.qadr[k][j]] = q[k, j]
d.qpos[2] = -rest[:, 2].min() + rc.FOOT_RADIUS + 0.003
mujoco.mj_forward(m, d)
for _ in range(1000):
    S._apply(q)
    mujoco.mj_step(m, d, nstep=10)
roll, pitch, _ = sim.quat_to_rpy(d.qpos[3:7])
print(f"(5) apres 2 s debout : z corps = {d.qpos[2]:.3f} m (attendu {-rest[:, 2].mean() + rc.FOOT_RADIUS:.3f}), "
      f"roulis {np.degrees(roll):.1f} deg, tangage {np.degrees(pitch):.1f} deg, couple max = {np.abs(d.actuator_force).max():.2f} N.m")
print("OK" if abs(roll) < 0.1 and abs(pitch) < 0.1 and d.qpos[2] > 0.15 else "ATTENTION : le robot ne tient pas debout")
