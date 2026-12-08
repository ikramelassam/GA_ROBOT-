"""
Cinematique du VRAI robot (SPIDER.xml / URDF SolidWorks), lue dans le modele MuJoCo.
[famille : robot (configuration et cinematique)]

Les reperes SolidWorks ont des axes inclines et des 'ref' (zero d'articulation) decales : on ne peut pas
utiliser une formule d'IK a la main avec L1, L2, L3. On construit donc la chaine
    corps -> coxa -> femur -> tibia -> centre du pied (site FR/FL/RL/RR)
directement depuis le modele (positions, quaternions, axes, ref), de facon vectorisee, puis on resout la
cinematique inverse par Levenberg-Marquardt. fk_check() verifie la chaine contre MuJoCo.
"""
import numpy as np
import mujoco

# Numerotation du code (convention A) -> numero de patte du VRAI modele : definie une seule fois dans robot_config
#   code : 1 AvG, 2 AvD, 3 ArD, 4 ArG      reel : 1 AvD (FR), 2 AvG (FL), 3 ArG (RL), 4 ArD (RR)
from robot.robot_config import CODE_TO_REAL, SITE_OF_REAL


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rot_axis(axis, ang):
    """Rodrigues, vectorise : ang (...,) -> (...,3,3)"""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    c, s = np.cos(ang)[..., None, None], np.sin(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class LegChain:
    def __init__(self, model, real_k):
        self.k = real_k
        self.bodies = [model.body(f"{n}{real_k}") for n in ("Coxa", "Femur", "Tibia")]
        self.joints = [model.joint(f"{n}{real_k}_Joint") for n in ("Coxa", "Femur", "Tibia")]
        self.p = [model.body_pos[b.id].copy() for b in self.bodies]
        self.R = [_quat_to_mat(model.body_quat[b.id]) for b in self.bodies]
        self.axis = [model.jnt_axis[j.id].copy() for j in self.joints]
        self.ref = np.array([model.qpos0[model.jnt_qposadr[j.id]] for j in self.joints])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.joints])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.joints])
        self.site = model.site(SITE_OF_REAL[real_k]).pos.copy() if False else model.site_pos[model.site(SITE_OF_REAL[real_k]).id].copy()
        self.qadr = [int(model.jnt_qposadr[j.id]) for j in self.joints]
        self.dadr = [int(model.jnt_dofadr[j.id]) for j in self.joints]
        self.c1 = self.p[0].copy()
        # lacet de la patte = direction de l'axe x du repere coxa (le quaternion de Coxa3/4 est retourne : lire w,z ne marche pas)
        self.yaw = float(np.arctan2(self.R[0][1, 0], self.R[0][0, 0]))

    def fk(self, q):
        """q (...,3) en rad (valeurs de qpos) -> centre du pied dans le repere du corps (...,3)."""
        q = np.asarray(q, float)
        pos, Rt = np.zeros(q.shape[:-1] + (3,)), np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3))
        for i in range(3):
            pos = pos + (Rt @ self.p[i][:, None])[..., 0]
            Rt = Rt @ self.R[i] @ _rot_axis(self.axis[i], q[..., i] - self.ref[i])
        return pos + (Rt @ self.site[:, None])[..., 0]

    def jac(self, q, eps=1e-6):
        q = np.asarray(q, float)
        f0 = self.fk(q)
        J = np.zeros(q.shape[:-1] + (3, 3))
        for j in range(3):
            dq = q.copy()
            dq[..., j] += eps
            J[..., :, j] = (self.fk(dq) - f0) / eps
        return f0, J

    def ik(self, target, q0, iters=40, tol=1e-5):
        """target (...,3) dans le repere du corps. LM projete sur les butees. Retourne q, ok (residu < 0,1 mm)."""
        target = np.asarray(target, float)
        q = np.broadcast_to(q0, target.shape).copy()
        lam = 1e-4
        for _ in range(iters):
            f, J = self.jac(q)
            e = target - f
            JT = np.swapaxes(J, -1, -2)
            H = JT @ J + lam * np.eye(3)
            dq = np.linalg.solve(H, (JT @ e[..., None]))[..., 0]
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
            if np.max(np.abs(e)) < tol:
                break
        err = np.linalg.norm(target - self.fk(q), axis=-1)
        return q, err < 1e-4


def home_q(model, real_k):
    """Posture 'home' de l'equipe (keyframe du XML)."""
    return np.array([model.key_qpos[0][model.jnt_qposadr[model.joint(f"{n}{real_k}_Joint").id]]
                     for n in ("Coxa", "Femur", "Tibia")])


def fk_check(model, n=20, seed=0):
    """Ecart max (m) entre la chaine FK maison et MuJoCo sur des postures aleatoires. Doit etre < 1e-6."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(model)
    worst = 0.0
    for rk in (1, 2, 3, 4):
        ch = LegChain(model, rk)
        for _ in range(n):
            q = rng.uniform(ch.lo, ch.hi)
            mujoco.mj_resetData(model, d)
            for a, v in zip(ch.qadr, q):
                d.qpos[a] = v
            mujoco.mj_forward(model, d)
            sid = model.site(SITE_OF_REAL[rk]).id
            bid = model.body("base_link").id
            Rb = d.xmat[bid].reshape(3, 3)
            p = Rb.T @ (d.site_xpos[sid] - d.xpos[bid])
            worst = max(worst, np.linalg.norm(p - ch.fk(q)))
    return worst
