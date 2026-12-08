"""
Fonction de fitness (note d'une recette) et environnements randomises.
[famille : fitness (note et mondes aleatoires)]

F = v_x - 0.5 |v_y| - 0.2 |vitesse de lacet| - 0.2 inclinaison_rms
    - 5 x fraction de consignes inatteignables - 10 x max(0, saturation - 0.85)
  (v en cm/s, lacet en deg/s, inclinaison en deg)
Chute : F = -100 + 50 x (t_chute / duree)   -> toujours pire qu'une marche sans chute.
"""
import numpy as np
from gait import gait
from robot import robot_config as rc


def score(res, n_points=None):
    T = res["duration"]
    if res["fell"]:
        return -100.0 + 50.0 * res["t_fall"] / T
    vx = 100 * res["dx"] / T
    vy = 100 * abs(res["dy"]) / T
    yaw_rate = np.degrees(abs(res["dyaw"])) / T
    tilt = np.degrees(res["tilt_rms"])
    frac_unreach = res["unreachable"] / max(1, n_points or 1)
    F = vx - 0.5 * vy - 0.2 * yaw_rate - 0.2 * tilt
    F -= 5.0 * frac_unreach + 10.0 * max(0.0, res["sat"] - 0.85)
    return float(F)


NOMINAL_ENV = dict(friction=rc.FLOOR_FRICTION, mass_scale=1.0, payload=0.0, kp_scale=1.0,
                   latency_steps=0, speed_scale=1.0, joint_offsets=np.zeros((4, 3)))


def sample_env(rng):
    """Randomisation de domaine : plages choisies a partir des incertitudes reelles du projet."""
    return dict(friction=rng.uniform(0.5, 1.1),        # sol inconnu (carrelage, lino, beton)
                mass_scale=rng.uniform(0.9, 1.15),      # masse finale du chassis incertaine
                payload=rng.choice([0.0, rc.PAYLOAD_MASS]),
                kp_scale=rng.uniform(0.7, 1.3),          # raideur reelle du servo non mesuree
                latency_steps=int(rng.integers(0, 3)),   # 0 a 40 ms de retard de commande
                speed_scale=rng.uniform(0.8, 1.1),       # vitesse servo selon tension batterie
                joint_offsets=rng.normal(0, 2.0 * rc.DEG, (4, 3)))  # calage des palonniers


class Evaluator:
    """Evalue une recette (V1 ou V2) dans un environnement donne."""

    def __init__(self, sim, encoding="v1", plus=False):
        self.sim = sim
        self.encoding = encoding
        self.plus = plus   # fitness enrichie (decision D-27) : lever reel et glissement
        self.rest = sim.rest_feet_body()
        m = sim.model
        self.nom = dict(friction=m.geom_friction[:, 0].copy(), mass=m.body_mass.copy(),
                        inertia=m.body_inertia.copy(), gain=m.actuator_gainprm[:, 0].copy(),
                        bias=m.actuator_biasprm[:, :3].copy())
        self.base_id = m.body("base_link").id
        self.nom["ipos"] = m.body_ipos[self.base_id].copy()
        self.nom["gravity"] = m.opt.gravity.copy()

    def set_env(self, env):
        m = self.sim.model
        m.geom_friction[:, 0] = self.nom["friction"] * 0 + env["friction"]
        s = env["mass_scale"] + env["payload"] / self.nom["mass"][self.base_id]
        m.body_mass[:] = self.nom["mass"]
        m.body_inertia[:] = self.nom["inertia"]
        m.body_mass[self.base_id] *= s
        m.body_inertia[self.base_id] *= s
        m.actuator_gainprm[:, 0] = self.nom["gain"] * env["kp_scale"]
        m.actuator_biasprm[:, 1] = self.nom["bias"][:, 1] * env["kp_scale"]
        # perturbations ajoutees (document 3) : centre de masse decale et sol incline
        co = env.get("com_offset", (0.0, 0.0))
        m.body_ipos[self.base_id] = self.nom["ipos"] + np.array([co[0], co[1], 0.0])
        tx, ty = env.get("gravity_tilt", (0.0, 0.0))
        g = 9.81
        sx, sy = np.sin(tx), np.sin(ty)
        m.opt.gravity[:] = [g * sx, g * sy, -g * np.sqrt(max(0.0, 1 - sx * sx - sy * sy))]

    def traj_and_duration(self, x):
        if self.encoding == "v1":
            return gait.v1_traj(x, self.rest), gait.eval_duration(gait.v1_period(x))
        return gait.v2_traj(x, self.rest), gait.eval_duration(gait.v2_period(x))

    def run(self, x, env=None, record=False, settle=0.5):
        env = env or NOMINAL_ENV
        self.set_env(env)
        traj, dur = self.traj_and_duration(x)
        res = self.sim.evaluate(traj, dur, env=env, record=record or self.plus, settle=settle)
        n_pts = int(round(dur * rc.CTRL_HZ)) * 4
        res["F"] = score(res, n_pts)
        if self.plus:
            L = res["log"] if record else res.pop("log")
            tr = traj(L[:, 0])
            cl = []
            for k in range(4):
                sw = tr[:, k, 2] > self.rest[k, 2] + 1e-6
                cl.append((L[sw, 7 + k].max() - self.sim.geo.foot_r) * 1000 if sw.any() else 0.0)
            res["clear_min_mm"] = float(min(cl))
            if not res["fell"]:
                slip_ratio = res["slip"] / max(abs(res["dx"]), 0.05)
                res["F"] -= 0.5 * max(0.0, 10.0 - res["clear_min_mm"]) + 0.5 * slip_ratio
        if self.encoding == "v1":
            res["violation"] = gait.v1_violations(x)
        return res

    def __call__(self, x, envs=None):
        envs = envs or [NOMINAL_ENV]
        return float(np.mean([self.run(x, e)["F"] for e in envs]))
