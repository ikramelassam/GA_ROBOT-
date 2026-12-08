"""
Chargement du modele du robot (spider/SPIDER.xml, ou un URDF) dans MuJoCo (via MjSpec) et evaluation d'une marche.
[famille : simulation (MuJoCo)]

Chaine : XML/URDF -> MjSpec (+ articulation libre, sol, actionneurs, reglages)
         -> MjModel -> boucle de commande a 50 Hz -> metriques -> fitness.
"""
import numpy as np
import mujoco
from robot import robot_config as rc
from robot import robot_real as rr

# Numerotation du code (A : 1 AvG, 2 AvD, 3 ArD, 4 ArG) -> pattes du VRAI modele (rr.CODE_TO_REAL)
JOINT_MAP = {k: tuple(f"{n}{rr.CODE_TO_REAL[k]}_Joint" for n in ("Coxa", "Femur", "Tibia")) for k in (1, 2, 3, 4)}
BASE_LINK = "base_link"


def build_model(model_path, timestep=0.002, integrator="implicitfast", cone="elliptic",
                kp=rc.KP, kv=rc.KV, tau_max=rc.TAU_MAX, armature=rc.ARMATURE,
                damping=rc.JOINT_DAMPING, friction=rc.FLOOR_FRICTION, payload=0.0, obstacle=None):
    """Charge le XML (ou l'URDF) reel de l'equipe puis applique NOS reglages de simulation."""
    spec = mujoco.MjSpec.from_file(model_path)
    spec.option.timestep = timestep
    spec.option.integrator = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
                              "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                              "rk4": mujoco.mjtIntegrator.mjINT_RK4}[integrator]
    spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                        "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[cone]
    base = spec.body(BASE_LINK)
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in base.joints):   # un URDF est fixe au monde
        base.add_freejoint(name="racine")
    if payload > 0:
        b = base.add_body(name="charge", pos=[0.12, 0, 0.06])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], mass=payload,
                   contype=0, conaffinity=0)
    # sol : on reutilise celui du XML s'il existe
    try:
        fl = spec.geom("floor")
        fl.name = "sol"
        fl.contype, fl.conaffinity = 1, 2
        fl.friction = [friction, 0.005, 0.0001]
    except Exception:
        spec.worldbody.add_geom(name="sol", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1],
                                friction=[friction, 0.005, 0.0001], contype=1, conaffinity=2)
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    if obstacle is not None:
        hb, x0, depth = obstacle
        spec.worldbody.add_geom(name="obstacle", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[depth / 2, 0.4, hb / 2], pos=[x0 + depth / 2, 0, hb / 2],
                                friction=[friction, 0.005, 0.0001], contype=1, conaffinity=2)
    # contacts : le robot touche le sol, jamais lui-meme ; les geoms purement visuels restent inertes
    for g in spec.geoms:
        if g.name in ("sol", "obstacle"):
            continue
        if g.contype == 0 and g.conaffinity == 0:
            continue
        g.contype, g.conaffinity = 2, 1
        g.friction = [friction, 0.005, 0.0001]
    # actionneurs : on remplace ceux du XML par les notres (memes valeurs par defaut = celles de l'equipe)
    for a in list(spec.actuators):
        spec.delete(a)
    for k, names in JOINT_MAP.items():
        for jn in names:
            j = spec.joint(jn)
            j.armature = armature
            j.damping = [damping, 0, 0]
            j.frictionloss = rc.JOINT_FRICTIONLOSS
            a = spec.add_actuator(name="m_" + jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=kp, kv=kv)
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-tau_max, tau_max]
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.ctrlrange = list(j.range)
    model = spec.compile()
    return model, spec


class LegGeometry:
    """Geometrie de chaque patte LUE DANS LE MODELE REEL (chaine FK/IK numerique : robot_real.py)."""

    def __init__(self, model):
        self.chain = [rr.LegChain(model, rr.CODE_TO_REAL[k]) for k in (1, 2, 3, 4)]
        self.c1 = [c.c1.copy() for c in self.chain]
        self.yaw = [c.yaw for c in self.chain]
        self.qadr = [c.qadr for c in self.chain]
        self.dadr = [c.dadr for c in self.chain]
        self.L = [(0.0, 0.0, 0.0)] * 4                      # plus utilise (IK numerique)
        self.site = [model.site(rr.SITE_OF_REAL[rr.CODE_TO_REAL[k]]).id for k in (1, 2, 3, 4)]
        self.foot_geom = [model.geom(f"Tibia{rr.CODE_TO_REAL[k]}_col_foot0").id for k in (1, 2, 3, 4)]
        self.foot_r = rc.FOOT_RADIUS                         # hauteur du centre du pied (site) a plat sur le sol


def leg_ik(target_leg, L):
    """Cinematique inverse d'une patte (vectorisee).
    target_leg : (..., 3) dans le repere de la patte (origine sur l'axe C1, x radial
    vers l'exterieur, z vers le haut). Configuration 'genou en haut' (architecture 2).
    Convention de l'equipe : alpha (femur) et beta (tibia) depuis l'horizontale, sens trigo.
    Articulations : q1 = lacet, q2 = alpha, q3 = beta - alpha.
    Retourne q (..., 3) et un masque 'atteignable'."""
    L1, L2, L3 = L
    x, y, z = target_leg[..., 0], target_leg[..., 1], target_leg[..., 2]
    q1 = np.arctan2(y, x)
    r = np.hypot(x, y) - L1
    D = np.hypot(r, z)
    Dmax, Dmin = L2 + L3 - 1e-4, abs(L2 - L3) + 1e-4
    ok = (D <= Dmax) & (D >= Dmin)
    Dc = np.clip(D, Dmin, Dmax)
    phi = np.arctan2(z, r)
    gam = np.arccos(np.clip((L2**2 + Dc**2 - L3**2) / (2 * L2 * Dc), -1, 1))
    alpha = phi + gam                       # genou au-dessus de la droite hanche-pied
    kx, kz = L2 * np.cos(alpha), L2 * np.sin(alpha)
    beta = np.arctan2(Dc * np.sin(phi) - kz, Dc * np.cos(phi) - kx)
    return np.stack([q1, alpha, beta - alpha], axis=-1), ok


def _seg_slip(c0, R0, c1, R1, r):
    """Glissement net d'un segment de contact : deplacement horizontal du centre du pied moins la part
    due au roulement (rotation du pied x rayon)."""
    R0 = np.asarray(R0).reshape(3, 3)
    R1 = np.asarray(R1).reshape(3, 3)
    dR = R1 @ R0.T
    ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
    if ang < 1e-9:
        rv = np.zeros(3)
    else:
        rv = ang / (2 * np.sin(ang)) * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    # rv x (0,0,r) = (rv_y r, -rv_x r, 0)
    dc = np.asarray(c1) - np.asarray(c0)
    return float(np.hypot(dc[0] - rv[1] * r, dc[1] + rv[0] * r))


def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class Simulator:
    def __init__(self, urdf_path, **kw):
        self.urdf_path = urdf_path
        self.kw = kw
        self.model, _ = build_model(urdf_path, **kw)
        self.data = mujoco.MjData(self.model)
        self.geo = LegGeometry(self.model)
        self.torso_geoms = set(g for g in range(self.model.ngeom)
                               if self.model.geom_bodyid[g] == self.model.body(BASE_LINK).id)
        self.floor = self.model.geom("sol").id
        self.torso_arr = np.array(sorted(self.torso_geoms))
        m = self.model
        self.act_ids = [[m.actuator("m_" + n).id for n in names] for names in JOINT_MAP.values()]
        self.act_flat = np.array(self.act_ids).ravel()

    def body_to_leg(self, k, p_body):
        c, s = np.cos(self.geo.yaw[k]), np.sin(self.geo.yaw[k])
        v = p_body - self.geo.c1[k]
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])

    def rest_feet_body(self):
        """Position de repos du centre de chaque pied dans le repere du corps (posture rc.REST_Q)."""
        return np.array([self.geo.chain[k].fk(np.array(rc.REST_Q)) for k in range(4)])

    def joint_targets(self, feet_body):
        """feet_body (..., 4, 3) -> consignes articulaires (..., 4, 3) et nb de points non atteignables.
        'Atteignable' = la cinematique inverse converge (residu < 0,1 mm) en respectant les butees du XML."""
        feet_body = np.asarray(feet_body, float)
        q = np.zeros_like(feet_body)
        unreachable = 0
        for k in range(4):
            q[..., k, :], ok = self.geo.chain[k].ik(feet_body[..., k, :], np.array(rc.REST_Q))
            unreachable += int(np.size(ok) - np.count_nonzero(ok))
        return q, unreachable

    def foot_pos(self):
        return np.array([self.data.site_xpos[s] for s in self.geo.site])

    def foot_contact(self):
        """bool (4,) : le pied touche le sol (contacts MuJoCo reels, pas un seuil de hauteur)."""
        d = self.data
        out = np.zeros(4, bool)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.floor or c.geom2 == self.floor:
                g = c.geom2 if c.geom1 == self.floor else c.geom1
                for k, fg in enumerate(self.geo.foot_geom):
                    if g == fg:
                        out[k] = True
        return out

    def evaluate(self, foot_traj, duration, env=None, settle=0.5, record=False, settle_from_table=False,
                 phase_mask=None):
        """foot_traj(t) -> (4,3) positions des pieds dans le repere du corps.
        env : dict de perturbations (latence en pas de commande, bruit, etc.).
        settle_from_table : la pose initiale est la premiere ligne de la table (recette V3),
        et le corps est pose a la hauteur correspondante."""
        env = env or {}
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        n_sub = int(round(1.0 / (rc.CTRL_HZ * m.opt.timestep)))
        dt_c = n_sub * m.opt.timestep
        if settle_from_table:
            f0 = foot_traj(np.array([0.0]))[0]
            q0, _ = self.joint_targets(f0)
            d.qpos[2] = -np.min(f0[:, 2]) + self.geo.foot_r + 0.003
        else:
            rest = self.rest_feet_body()
            q0, _ = self.joint_targets(rest)
        for k in range(4):
            for j in range(3):
                d.qpos[self.geo.qadr[k][j]] = q0[k, j]
        mujoco.mj_forward(m, d)
        lat = int(env.get("latency_steps", 0))
        slew = rc.OMEGA_MAX * env.get("speed_scale", 1.0) * dt_c
        offs = env.get("joint_offsets", np.zeros((4, 3)))   # erreur de calage du palonnier
        cmd_prev = q0.copy()
        buf = [q0.copy()] * (lat + 1)
        db = float(env.get("deadband", 0.0))            # zone morte du servo (rad)
        applied = q0.copy() + offs
        push = env.get("push", None)                     # (t0, fx, fy, duree) poussee horizontale sur le corps
        bid = self.model.body(BASE_LINK).id
        d.xfrc_applied[:] = 0.0
        # phase de pose
        for _ in range(int(settle / dt_c)):
            self._apply(q0 + offs)
            mujoco.mj_step(m, d, nstep=n_sub)
        p0 = d.qpos[0:3].copy()
        _, _, yaw0 = quat_to_rpy(d.qpos[3:7])
        n_ctrl = int(round(duration / dt_c))
        # boucle ouverte : toute la table de consignes est calculee a l'avance
        table, unreach = self.joint_targets(foot_traj(np.arange(n_ctrl) * dt_c))
        tilt2, fell, t_fall = 0.0, False, duration
        sat, energy, slip, slip_true, slip_net = 0.0, 0.0, 0.0, 0.0, 0.0
        swm = phase_mask(np.arange(n_ctrl) * dt_c) if phase_mask is not None else np.zeros((n_ctrl, 4), bool)
        seg_open = [False] * 4
        seg_c = [None] * 4
        seg_R = [None] * 4
        seg_ph = [None] * 4
        vel6 = np.zeros(6)
        r_c = np.array([0.0, 0.0, -self.geo.foot_r])
        z_hist = []
        log = [] if record else None
        foot_prev = None
        for i in range(n_ctrl):
            t = i * dt_c
            q_des = table[i]
            # limite de vitesse du servo (pente maximale de la consigne)
            cmd = cmd_prev + np.clip(q_des - cmd_prev, -slew, slew)
            cmd_prev = cmd
            buf.append(cmd.copy())
            c_out = buf.pop(0) + offs
            if db > 0:      # le servo ne bouge que si la consigne change d'au moins la zone morte
                upd = np.abs(c_out - applied) >= db
                applied = np.where(upd, c_out, applied)
                c_out = applied
            self._apply(c_out)
            if push is not None:
                on = push[0] <= t < push[0] + push[3]
                d.xfrc_applied[bid, 0] = push[1] if on else 0.0
                d.xfrc_applied[bid, 1] = push[2] if on else 0.0
            mujoco.mj_step(m, d, nstep=n_sub)
            f = d.actuator_force
            energy += np.sum(np.abs(f * d.actuator_velocity)) * dt_c   # puissance mecanique (approx. 50 Hz)
            sat = max(sat, np.max(np.abs(f)) / rc.TAU_MAX)
            roll, pitch, yaw = quat_to_rpy(d.qpos[3:7])
            tilt2 += roll**2 + pitch**2
            z_hist.append(d.qpos[2])
            # glissement des pieds en appui
            fp = self.foot_pos()
            cont = self.foot_contact()
            if foot_prev is not None:
                on_ground = cont
                slip += np.sum(np.linalg.norm((fp - foot_prev)[on_ground, :2], axis=1))
            foot_prev = fp
            # glissement NET : deplacement du point de contact par segment de contact (meme phase commandee),
            # roulement du pied spherique retranche ; insensible aux vibrations du contact
            for kk, g in enumerate(self.geo.foot_geom):
                contact = bool(cont[kk])
                ph = bool(swm[i, kk])
                if seg_open[kk] and ((not contact) or ph != seg_ph[kk]):
                    slip_net += _seg_slip(seg_c[kk], seg_R[kk], fp[kk], d.site_xmat[self.geo.site[kk]], 0.0)
                    seg_open[kk] = False
                if contact and not seg_open[kk]:
                    seg_open[kk], seg_c[kk], seg_R[kk], seg_ph[kk] = True, fp[kk].copy(), d.site_xmat[self.geo.site[kk]].copy(), ph
            # glissement VRAI : vitesse horizontale du point de contact (le roulement ne compte pas)
            for kk, sid in enumerate(self.geo.site):
                if cont[kk]:
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel6, 0)
                    slip_true += (vel6[3] ** 2 + vel6[4] ** 2) ** 0.5 * dt_c
            if record:
                log.append((t, *d.qpos[0:3], roll, pitch, yaw, *fp[:, 2]))
            if self._fallen(roll, pitch):
                fell, t_fall = True, t
                break
        for kk in range(4):
            if seg_open[kk]:
                slip_net += _seg_slip(seg_c[kk], seg_R[kk], d.site_xpos[self.geo.site[kk]], d.site_xmat[self.geo.site[kk]], 0.0)
        d.xfrc_applied[:] = 0.0
        n_done = i + 1
        dp = d.qpos[0:3] - p0
        _, _, yaw1 = quat_to_rpy(d.qpos[3:7])
        dyaw = np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0))
        res = dict(dx=dp[0], dy=dp[1], dyaw=dyaw, duration=duration, fell=fell, t_fall=t_fall,
                   tilt_rms=np.sqrt(tilt2 / n_done), z_std=float(np.std(z_hist)),
                   unreachable=unreach, sat=sat, energy=energy, slip=slip, slip_true=slip_true, slip_net=slip_net,
                   speed=dp[0] / duration)
        res["cot"] = energy / (self.total_mass() * 9.81 * max(abs(dp[0]), 1e-3))
        if record:
            res["log"] = np.array(log)
        return res

    def _apply(self, q):
        self.data.ctrl[self.act_flat] = q.ravel()

    def _fallen(self, roll, pitch):
        if abs(roll) > 0.6 or abs(pitch) > 0.6:
            return True
        n = self.data.ncon
        if n == 0:
            return False
        g = self.data.contact.geom[:n]
        hit = np.isin(g, self.torso_arr).any(axis=1) & (g == self.floor).any(axis=1)
        return bool(hit.any())

    def total_mass(self):
        return float(np.sum(self.model.body_mass))
