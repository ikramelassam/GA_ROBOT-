"""
Evaluation de la recette V3 et fitness « d'expert » (objectif + contraintes, regles de Deb).
[famille : fitness (note et mondes aleatoires)]

Objectif (a maximiser, cm/s) : f = v_x - 0,5 |v_y| - 0,2 |lacet (deg/s)|
Contraintes (violation normalisee, 0 si respectee) :
  chute                       10 + (1 - t_chute / duree)
  consignes inatteignables    10 x fraction
  lever reel minimal          >= CLEAR_MIN
  glissement par metre        <= SLIP_MAX
  saturation des servos       <= SAT_MAX
  vitesse articulaire requise <= QD_FRAC x omega_max   (a priori, sans simulation)
  marge ZMP commandee         >= ZMP_MIN                (a priori)
  vitesse                     <= 20 cm/s (plafond du CdC)
Score : f si faisable, sinon -1000 - somme des violations.
=> dans un tournoi, une recette faisable bat toujours une infaisable, et deux infaisables sont
departagees par leur violation : ce sont exactement les regles de Deb (2000).
"""
import numpy as np
import mujoco
from fitness import fitness
from gait import gait_v3
from robot import robot_config as rc

CLEAR_MIN = 0.012     # m
SLIP_MAX = 0.5        # m de glissement NET des pieds par m parcouru
SAT_MAX = 0.90
QD_FRAC = 0.8
ZMP_MIN = 0.002       # m
ACC_MAX = 1.5         # m/s2 : acceleration commandee du corps (frottement mu=0,5 avec marge ~3)
V_CAP = 20.0          # cm/s


def sample_env_v2(rng):
    """Environnements du document 3 : ceux du document 1 PLUS ce qui rend la marge utile en simulation
    (centre de masse decale, sol incline, poussee laterale) et la zone morte des servos (Bittle : 1 deg)."""
    e = fitness.sample_env(rng)
    e["com_offset"] = tuple(rng.uniform(-0.008, 0.008, 2))            # +-8 mm (budget d'incertitude)
    ang, mag = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(0, 4.0))
    e["gravity_tilt"] = (mag * np.cos(ang), mag * np.sin(ang))         # pente de 0 a 4 deg, direction quelconque
    if rng.random() < 0.5:
        a = rng.uniform(0, 2 * np.pi)
        e["push"] = (rng.uniform(2.0, 9.0), 3.0 * np.cos(a), 3.0 * np.sin(a), 0.2)   # 3 N pendant 0,2 s
    e["deadband"] = np.radians(rng.uniform(0.0, 1.5))
    return e


def env_sets():
    """Trois jeux disjoints : validation (choisir) et test (rapporter) ; l'entrainement tire au hasard."""
    rv, rt = np.random.default_rng(777), np.random.default_rng(999)
    return [sample_env_v2(rv) for _ in range(20)], [sample_env_v2(rt) for _ in range(50)]


def com_body(sim):
    """Centre de masse du robot dans le repere du corps, en posture de repos."""
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d)
    q0, _ = sim.joint_targets(sim.rest_feet_body())
    for k in range(4):
        for j in range(3):
            d.qpos[sim.geo.qadr[k][j]] = q0[k, j]
    mujoco.mj_forward(m, d)
    bid = m.body("base_link").id
    R = d.xmat[bid].reshape(3, 3)
    return R.T @ (d.subtree_com[bid] - d.xpos[bid])


DIST_MIN = 0.005      # m : distance minimale entre pieces de deux pattes voisines


def leg_geoms(sim):
    """Formes de chaque patte (coxa, femur, tibia, pied), numerotation du code ; visuels inclus (distance seulement)."""
    from robot import robot_real as rr
    m = sim.model
    out = []
    for k in range(1, 5):
        rk = rr.CODE_TO_REAL[k]
        bodies = {m.body(f"{n}{rk}").id for n in ("Coxa", "Femur", "Tibia")}
        out.append([g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies])
    return out


def min_leg_distance(sim, feet_table, geoms, n=60):
    """Distance minimale entre les pattes voisines (1-2, 2-3, 3-4, 4-1) sur le cycle, corps fixe.
    Les collisions entre pattes sont desactivees dans la simulation : on les verifie ici, a priori."""
    m = sim.model
    d = mujoco.MjData(m)
    idx = np.linspace(0, len(feet_table) - 1, n).astype(int)
    q, _ = sim.joint_targets(feet_table[idx])
    best = np.inf
    for row in q:
        for k in range(4):
            for j in range(3):
                d.qpos[sim.geo.qadr[k][j]] = row[k, j]
        mujoco.mj_kinematics(m, d)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            for g1 in geoms[a]:
                for g2 in geoms[b]:
                    best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None))
    return float(best)


class EvaluatorV3(fitness.Evaluator):
    def __init__(self, sim, kp_model=rc.KP, objective="speed", **plan_kw):
        super().__init__(sim, "v2")
        self.c0 = com_body(sim)
        self.mass = sim.total_mass()
        self.kp_model = kp_model
        self.objective = objective
        self.plan_kw = plan_kw
        self.zc = -float(np.mean(self.rest[:, 2])) + sim.geo.foot_r + self.c0[2]
        self.geoms = leg_geoms(sim)
        self.check_collision = False      # active par les campagnes du document 3

    def plan(self, x, **kw):
        k = dict(self.plan_kw)
        k.update(kw)
        return gait_v3.PlanV3(x, self.sim.geo, self.rest, self.c0, self.mass, self.kp_model, **k)

    def run(self, x, env=None, record=False, settle=0.5, plan=None, apriori=True):
        env = env or fitness.NOMINAL_ENV
        self.set_env(env)
        P = plan or self.plan(x)
        dur = P.duration()
        res = self.sim.evaluate(P.traj(self.sim), dur, env=env, record=True, settle=settle,
                                settle_from_table=True, phase_mask=P.swing_mask)
        L = res["log"] if record else res.pop("log")
        # lever reel : hauteur max du pied pendant ses vols, minimum sur les 4 pattes
        sw = P.swing_mask(L[:, 0])
        cl = [(L[sw[:, k], 7 + k].max() - self.sim.geo.foot_r) if sw[:, k].any() else 0.0 for k in range(4)]
        res["clear_mm"] = 1000 * float(np.mean(cl))
        res["clear_min_mm"] = 1000 * float(np.min(cl))
        dist = max(abs(res["dx"]), 1e-3)
        res["slip_ratio"] = res["slip_net"] / dist           # glissement net par metre parcouru
        if apriori:
            ap = P.a_priori(self.sim, zc=self.zc)
            res.update({k: v for k, v in ap.items() if k in ("marge_stat", "marge_zmp", "acc_max", "qd_max",
                                                            "shift_amp", "F_max", "v_ideal")})
            if self.check_collision:
                t = np.linspace(0, P.T, 120, endpoint=False)
                res["dist_pattes"] = min_leg_distance(self.sim, P.build(t, self.sim)[0], self.geoms)
        res["F_obj"], res["viol"], res["viol_detail"] = self.score(res)
        res["F"] = res["F_obj"] if res["viol"] == 0 else -1000.0 - res["viol"]
        return res

    def score(self, r):
        T = r["duration"]
        vx = 100 * r["dx"] / T
        f = vx - 0.5 * 100 * abs(r["dy"]) / T - 0.2 * np.degrees(abs(r["dyaw"])) / T
        if self.objective == "cot":            # variante : efficacite energetique
            f = -r["cot"] if vx > 3.0 else -50 + vx
        v = {}
        if r["fell"]:
            v["chute"] = 10.0 + (1 - r["t_fall"] / T)
        n_pts = int(round(T * rc.CTRL_HZ)) * 4
        if r["unreachable"] > 0:
            v["inatteignable"] = 10.0 * r["unreachable"] / n_pts
        v["lever"] = max(0.0, (CLEAR_MIN * 1000 - r["clear_min_mm"]) / (CLEAR_MIN * 1000))
        v["glissement"] = max(0.0, (r["slip_ratio"] - SLIP_MAX) / SLIP_MAX)
        v["saturation"] = max(0.0, (r["sat"] - SAT_MAX) / (1 - SAT_MAX))
        if "qd_max" in r:
            v["vitesse_art"] = max(0.0, (r["qd_max"] / (QD_FRAC * rc.OMEGA_MAX) - 1.0))
            v["zmp"] = max(0.0, (ZMP_MIN - r["marge_zmp"]) / 0.01)
            v["acceleration"] = max(0.0, (r["acc_max"] - ACC_MAX) / ACC_MAX)
        if "dist_pattes" in r:
            v["collision"] = max(0.0, (DIST_MIN - r["dist_pattes"]) / DIST_MIN)
        v["plafond_v"] = max(0.0, (vx - V_CAP) / V_CAP)
        v = {k: float(x) for k, x in v.items() if x > 0}
        return float(f), float(sum(v.values())), v

    def __call__(self, x, envs=None):
        envs = envs or [fitness.NOMINAL_ENV]
        P = self.plan(x)
        out = []
        for i, e in enumerate(envs):
            out.append(self.run(x, e, plan=P, apriori=True)["F"])
        return float(np.mean(out))
