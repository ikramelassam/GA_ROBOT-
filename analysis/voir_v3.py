"""Voir la marche complete de la V3 (avant, arriere ou rotation sur place), la piloter au clavier, la filmer, la mesurer.
[famille : analysis (statistiques, figures, visualisation)]

Usage (depuis la racine du projet) -- toutes les options : python -m analysis.voir_v3 --help
    python -m analysis.voir_v3                    -> fenetre 3D en direct, marche avant OPTIMISEE (souris : tourner / zoomer ; fermer = arreter)
    python -m analysis.voir_v3 --mode rotation    -> rotation sur place a gauche (meme recette optimisee)
    python -m analysis.voir_v3 --marche0          -> la marche 0 ecrite a la main (T = 2 s ; lente en rotation : T = 4 s, beta = 0,88)
    python -m analysis.voir_v3 --mode arriere     -> marche arriere (A < 0, ordre des pattes inverse dans le temps)
    python -m analysis.voir_v3 --lent             -> la meme chose, 2x plus lent (ou --vitesse 0.5)
    python -m analysis.voir_v3 --video            -> ecrit films/marche_v3.gif (films/marche_v3_<mode>.gif hors mode avant)
    python -m analysis.voir_v3 --ordre perimetre  -> ordre avant G -> arriere G -> arriere D -> avant D (au lieu de McGhee-Frank)
    python -m analysis.voir_v3 --recette T beta u_L A h dH dR m* kappa    (valeurs en s, -, -, m, m, m, m, m, -)
    python -m analysis.voir_v3 --A 0.06 --h 0.03  -> recette par defaut avec un seul gene change (ici A et h, en m)
    python -m analysis.voir_v3 --pente 3 --poussee 3 --charge   -> dans un monde perturbe
    python -m analysis.voir_v3 --mesures --fitness              -> sans fenetre : mesures + note officielle et regles depassees
    python -m analysis.voir_v3 --video --csv --contacts --traces-pieds --camera dessus
Par defaut : la recette OPTIMISEE de la campagne G1 (results/g1_valid.json : la plus souvent faisable sur les
50 mondes de test), dans tous les modes. --marche0 : la marche 0 de la V3 (gait_v3.BASE), ou la marche 0 lente
(gait_v3.BASE_LENTE) en rotation ; c'est aussi le repli si g1_valid.json est absent.
Exemple (T, beta, u_L du tome 3 ; A, h, m* = valeurs d'essai) :
    python -m analysis.voir_v3 --recette 3.32 0.825 0.46 0.040 0.025 0 0 0.010 1.0

Touches dans la fenetre : 1 avant, 2 arriere, 3 rotation a gauche, 4 rotation a droite, 0 arret (posture REST_Q),
+ / - vitesse (pave numerique sur un clavier AZERTY), espace pause, R reinitialiser.
Chaque changement de mode passe en douceur par la posture de repos (aucun saut de consigne envoye aux servos).

La fenetre et le film rejouent la table de consignes telle quelle (sans la limite de vitesse des servos de sim.evaluate) ;
--fitness donne la note OFFICIELLE (meme evaluateur que les campagnes, limite de vitesse comprise).
"""
import argparse, csv, threading, time
from collections import deque
import numpy as np
import mujoco
from simulation import sim
from gait import gait_v3
from fitness import fitness, fitness_v3
from robot import robot_config as rc
from robot.robot_config import FILMS, MODEL_PATH, RESULTS

URDF = MODEL_PATH
# mode affiche -> mode de la recette (gait_v3.PlanV3) ; la rotation a droite = rotation avec A < 0 (image miroir)
MODES = {"avant": "avant", "arriere": "arriere", "rotation": "rotation", "rotation_droite": "rotation"}

# codes GLFW des touches (position sur un clavier americain ; les chiffres du haut marchent aussi en AZERTY)
TOUCHES_MODE = {49: "avant", 321: "avant", 50: "arriere", 322: "arriere", 51: "rotation", 323: "rotation",
                52: "rotation_droite", 324: "rotation_droite", 48: "arret", 320: "arret"}
PLUS, MOINS, ESPACE, TOUCHE_R = (61, 334), (45, 333), 32, 82
AIDE_TOUCHES = """Touches (cliquer d'abord dans la fenetre) :
  1 avant   2 arriere   3 rotation a gauche   4 rotation a droite   0 arret (posture de repos)
  + / -  vitesse de la simulation (x1,25 ; pave numerique sur un clavier AZERTY)
  espace pause   R reinitialiser le robot   souris : tourner (gauche) / deplacer (droit) / zoomer (molette)
Raccourcis natifs du viewer MuJoCo : C points de contact, F forces de contact, T transparent,
  Tab / Maj+Tab panneaux de reglages (gauche / droite : tous les autres raccourcis y sont indiques).
  (Les touches 0 a 5 du viewer natif, qui masquent des groupes de formes, sont neutralisees ici.)"""
T_VERS_REPOS, T_REPOS, T_VERS_MARCHE = 0.5, 0.25, 0.5     # transition douce (s)
VITESSES = (0.25, 2.0)                                     # bornes de la vitesse de simulation
GENES = {"T": 0, "beta": 1, "A": 3, "h": 4}                # genes modifiables un par un en ligne de commande
COULEURS_PATTES = ([0.16, 0.47, 0.84, 1], [0.92, 0.41, 0.20, 1], [0.11, 0.69, 0.48, 1], [0.93, 0.63, 0.0, 1])
DUREE_POUSSEE = 0.2                                        # s, comme les mondes des campagnes (sample_env_v2)


# ------------------------------------------------------------------------------------------------ recette
def ordre_perimetre():
    """Ordre en tournant autour du robot : avant gauche -> arriere gauche -> arriere droite -> avant droite.
    (convention A : 1 AvG, 2 AvD, 3 ArD, 4 ArG ; l'ordre de depart devient 1, 4, 3, 2)"""
    def ph(beta, u):
        L = gait_v3.lag_from_u(beta, u)
        return np.array([0.0, 0.5 + L, 0.5, L]) % 1.0, L
    gait_v3.phases = ph


MARCHE0 = False          # True (--marche0) : recette par defaut = marche 0 ecrite a la main au lieu de la recette optimisee
_OPTIMISEE = []          # cache : [x] de la recette optimisee, ou [None] si results/g1_valid.json est absent


def recette_optimisee():
    """Recette V3 OPTIMISEE de la campagne G1 (results/g1_valid.json) : la plus souvent faisable sur les 50 mondes
    de test, puis la plus rapide (meme choix que voir_tout v3_opt). None si la validation n'a pas ete lancee."""
    if not _OPTIMISEE:
        from analysis.voir_tout import meilleure_g1
        try:
            x, m, s, _ = meilleure_g1()
            print(f"Recette par defaut : V3 OPTIMISEE (campagne G1, {m}, graine {s}) ; --marche0 pour la marche 0 ecrite a la main")
            _OPTIMISEE.append(x)
        except SystemExit:
            print("results/g1_valid.json absent : recette par defaut = marche 0 (lancer python -m campaigns.validate_g1 g1)")
            _OPTIMISEE.append(None)
    return None if _OPTIMISEE[0] is None else _OPTIMISEE[0].copy()


def recette(mode, x_impose=None, genes=None):
    """Genes de la recette pour un mode : x_impose s'il est donne, sinon la recette OPTIMISEE de la campagne G1
    (la marche 0, lente en rotation, avec --marche0 ou si l'optimisation n'a pas ete validee) ;
    genes = {indice: valeur} remplace des genes un par un (ex. {3: 0.06} pour A = 60 mm)."""
    x = None
    if x_impose is not None:
        x = np.array(x_impose, float)
    elif not MARCHE0:
        x = recette_optimisee()
    if x is None:
        x = (gait_v3.BASE_LENTE if MODES[mode] == "rotation" else gait_v3.BASE).copy()
    for i, val in (genes or {}).items():
        x[i] = val
    if mode == "rotation_droite":
        x[3] = -abs(x[3])            # arc parcouru par le pied en sens horaire
    return x


def raccord(q_de, q_vers, duree, dt):
    """Consignes intermediaires (courbe en S, vitesse nulle aux deux bouts) de q_de a q_vers en 'duree' secondes."""
    n = max(1, int(round(duree / dt)))
    s = gait_v3.smoothstep5(np.arange(1, n + 1) / n)
    return [q_de + (q_vers - q_de) * si for si in s]


# ------------------------------------------------------------------------------------------------ environnement
def environnement(a):
    """Monde perturbe demande en ligne de commande (meme format que fitness_v3.sample_env_v2), ou None (monde nominal).
    Les environnements des campagnes ne sont pas modifies : on construit seulement un dictionnaire ici."""
    demande = [a.pente, a.poussee, a.decalage_cdm, a.zone_morte, a.frottement, a.seed]
    if all(v is None for v in demande) and not a.charge:
        return None
    if a.seed is not None:            # un monde tire au hasard comme dans les campagnes
        env = fitness_v3.sample_env_v2(np.random.default_rng(a.seed))
    else:
        env = dict(fitness.NOMINAL_ENV)
        env["joint_offsets"] = np.zeros((4, 3))
    if a.frottement is not None:
        env["friction"] = a.frottement
    if a.charge:
        env["payload"] = rc.PAYLOAD_MASS
    if a.decalage_cdm is not None:
        env["com_offset"] = (a.decalage_cdm[0] / 1000, a.decalage_cdm[1] / 1000)
    if a.pente is not None:
        mag, ang = np.radians(a.pente), np.radians(a.direction_pente)
        env["gravity_tilt"] = (mag * np.cos(ang), mag * np.sin(ang))
    if a.poussee is not None:
        ang = np.radians(a.direction_poussee)
        env["push"] = (a.instant_poussee, a.poussee * np.cos(ang), a.poussee * np.sin(ang), DUREE_POUSSEE)
    if a.zone_morte is not None:
        env["deadband"] = np.radians(a.zone_morte)
    return env


def texte_env(env):
    if env is None:
        return "monde nominal"
    t = [f"frottement {env['friction']:.2f}", f"masse x{env['mass_scale']:.2f}", f"charge {1000 * env['payload']:.0f} g",
         f"kp x{env['kp_scale']:.2f}", f"retard {20 * env['latency_steps']} ms"]
    if "com_offset" in env:
        t.append(f"centre de masse decale ({1000 * env['com_offset'][0]:+.1f}, {1000 * env['com_offset'][1]:+.1f}) mm")
    if "gravity_tilt" in env:
        tx, ty = env["gravity_tilt"]
        t.append(f"pente {np.degrees(np.hypot(tx, ty)):.1f} deg (descend vers {np.degrees(np.arctan2(ty, tx)):.0f} deg)")
    if "push" in env:
        t0, fx, fy, du = env["push"]
        t.append(f"poussee {np.hypot(fx, fy):.1f} N vers {np.degrees(np.arctan2(fy, fx)):.0f} deg a t = {t0:.1f} s pendant {du} s")
    if env.get("deadband", 0) > 0:
        t.append(f"zone morte {np.degrees(env['deadband']):.2f} deg")
    if np.any(env["joint_offsets"]):
        t.append(f"calage des palonniers (ecart type {np.degrees(np.std(env['joint_offsets'])):.1f} deg)")
    return ", ".join(t)


# ------------------------------------------------------------------------------------------------ mesures
class Mesure:
    """Deplacement du corps entre deux instants : vitesse en x, lacet, derive (lecture seule de data.qpos)."""

    def __init__(self, d):
        self.p0 = d.qpos[0:3].copy()
        self.yaw_prec = sim.quat_to_rpy(d.qpos[3:7])[2]
        self.dyaw = 0.0                     # lacet CUMULE (rad) : peut depasser un demi-tour (rotation longue)

    def suivre(self, d):
        """A appeler a chaque pas : ajoute la petite rotation depuis le dernier appel (jamais ramenee a +-180 deg)."""
        yaw = sim.quat_to_rpy(d.qpos[3:7])[2]
        self.dyaw += np.arctan2(np.sin(yaw - self.yaw_prec), np.cos(yaw - self.yaw_prec))
        self.yaw_prec = yaw

    def valeurs(self, d, duree):
        self.suivre(d)
        dp = d.qpos[0:3] - self.p0
        return dp, self.dyaw, max(duree, 1e-9)

    def texte(self, d, duree, mode):
        dp, dyaw, duree = self.valeurs(d, duree)
        rot = MODES.get(mode) == "rotation"
        derive = np.hypot(dp[0], dp[1]) if rot else abs(dp[1])
        nom_derive = "derive du centre" if rot else "derive laterale"
        return (f"vitesse x = {1000 * dp[0] / duree:+.1f} mm/s | lacet = {np.degrees(dyaw) / duree:+.2f} deg/s | "
                f"{nom_derive} = {1000 * derive:.1f} mm en {duree:.1f} s")


def note_officielle(x, mode, env=None, kp=None, use_shift=True):
    """Note OFFICIELLE d'une recette (evaluateur des campagnes, pas de 2 ms, contraintes a priori et distance entre pattes),
    dans le monde 'env' (None = nominal). Affiche les mesures et la liste des regles depassees ; retourne le resultat."""
    S = sim.Simulator(URDF, timestep=0.002, kp=rc.KP if kp is None else kp)
    if MODES[mode] == "rotation":
        from campaigns.run_v3g import RotEvaluator          # note de la campagne GR (objectif = vitesse de rotation)
        ev = RotEvaluator(S)
    else:
        ev = fitness_v3.EvaluatorV3(S)
    ev.check_collision = True
    P = ev.plan(np.asarray(x, float), mode=MODES[mode], use_shift=use_shift)
    r = ev.run(np.asarray(x, float), env, plan=P, apriori=True)
    T = r["duration"]
    print(f"\n--- Note officielle ({'campagne GR, rotation' if MODES[mode] == 'rotation' else 'campagne G1'} ; {texte_env(env)}) ---")
    print(f"note = {r['F']:.3f} (objectif {r['F_obj']:.3f}{', unite deg/s' if MODES[mode] == 'rotation' else ', unite cm/s'}) | "
          f"faisable : {'OUI' if r['viol'] == 0 else 'NON'}{' | CHUTE' if r['fell'] else ''}")
    print(f"vitesse x {1000 * r['dx'] / T:+.1f} mm/s | vitesse y {1000 * r['dy'] / T:+.1f} mm/s | lacet {np.degrees(r['dyaw']) / T:+.2f} deg/s | "
          f"inatteignables {r['unreachable']}")
    print(f"lever min {r['clear_min_mm']:.1f} mm (>= {1000 * fitness_v3.CLEAR_MIN:.0f}) | glissement {r['slip_ratio']:.2f} "
          f"(<= {fitness_v3.SLIP_MAX}) | couple max {100 * r['sat']:.0f} % (<= {100 * fitness_v3.SAT_MAX:.0f} %) | "
          f"vitesse art. {r['qd_max']:.2f} rad/s (<= {fitness_v3.QD_FRAC * rc.OMEGA_MAX:.1f})")
    print(f"marge ZMP {1000 * r['marge_zmp']:.1f} mm (>= {1000 * fitness_v3.ZMP_MIN:.0f}) | acceleration {r['acc_max']:.2f} m/s2 "
          f"(<= {fitness_v3.ACC_MAX}) | distance entre pattes {1000 * r.get('dist_pattes', np.nan):.1f} mm "
          f"(>= {1000 * fitness_v3.DIST_MIN:.0f})")
    if r["viol_detail"]:
        print("regles depassees (violation normalisee) : " +
              ", ".join(f"{k} {v:.3f}" for k, v in sorted(r["viol_detail"].items(), key=lambda kv: -kv[1])))
    else:
        print("regles depassees : aucune")
    return r


# ------------------------------------------------------------------------------------------------ simulation rejouee
class Lecteur:
    """Simulateur + recette du mode courant + table de consignes (boucle ouverte), commun a la fenetre et au film."""

    def __init__(self, mode="avant", x_impose=None, genes=None, env=None, timestep=0.002, kp=None, use_shift=True):
        kw = {} if kp is None else {"kp": kp}
        self.S = sim.Simulator(URDF, timestep=timestep, **kw)
        self.ev = fitness_v3.EvaluatorV3(self.S)
        self.env = env
        if env is not None:
            self.ev.set_env(env)            # frottement, masses, charge, k_p, centre de masse, pente (fitness.Evaluator)
        m = self.S.model
        self.n_sub = int(round(1.0 / (rc.CTRL_HZ * m.opt.timestep)))
        self.dt_c = self.n_sub * m.opt.timestep
        self.x_impose, self.genes, self.use_shift = x_impose, genes, use_shift
        self.feet_repos = self.S.rest_feet_body()
        self.q_repos = self.S.joint_targets(self.feet_repos)[0]     # posture REST_Q, en consignes
        self.t = 0.0
        self.charger(mode)

    def charger(self, mode):
        """Construit la recette et la table du mode (sans toucher au robot)."""
        self.mode = mode
        self.x = recette(mode, self.x_impose, self.genes)
        kw = {} if self.use_shift else {"use_shift": False}
        self.P = self.ev.plan(self.x, mode=MODES[mode], **kw)
        dur = self.P.duration()                      # un nombre entier de cycles : la table boucle sans saut
        n_ctrl = int(round(dur / self.dt_c))
        self.feet = self.P.traj(self.S)(np.arange(n_ctrl) * self.dt_c)
        self.table, self.unreach = self.S.joint_targets(self.feet)
        print(f"Mode : {mode}")
        print(f"Recette {dict(zip(gait_v3.NAMES, np.round(self.x, 4)))}")
        print(f"Duree d'un parcours : {dur:.1f} s ({self.P.T:.2f} s par cycle). Le film repete la table en boucle.")
        print(f"Points inatteignables : {self.unreach} sur {self.table.shape[0] * 4} (pieds x pas de commande)", flush=True)

    def poser(self, q0=None, feet0=None):
        """Remet le robot a zero, pose a la premiere ligne de la table (ou a q0), stabilise 0,5 s."""
        S, m, d = self.S, self.S.model, self.S.data
        q0 = self.table[0] if q0 is None else q0
        feet0 = self.feet[0] if feet0 is None else feet0
        mujoco.mj_resetData(m, d)
        d.qpos[2] = -np.min(feet0[:, 2]) + S.geo.foot_r + 0.003
        for k in range(4):
            for j in range(3):
                d.qpos[S.geo.qadr[k][j]] = q0[k, j]
        mujoco.mj_forward(m, d)
        q_pose = q0
        if self.env is not None:         # memes effets que sim.evaluate : calage, retard, zone morte
            self.offs = np.asarray(self.env.get("joint_offsets", np.zeros((4, 3))))
            self.buf = [np.array(q0, float)] * (int(self.env.get("latency_steps", 0)) + 1)
            self.applied = q0 + self.offs
            q_pose = q0 + self.offs
        for _ in range(int(0.5 / self.dt_c)):
            S._apply(q_pose)
            mujoco.mj_step(m, d, nstep=self.n_sub)
        self.t = 0.0

    def pas(self, q):
        """Un pas de commande (20 ms) : applique la consigne q puis avance la physique."""
        if self.env is not None:
            q = self._perturber(q)
        self.S._apply(q)
        mujoco.mj_step(self.S.model, self.S.data, nstep=self.n_sub)
        self.t += self.dt_c

    def _perturber(self, q):
        """Retard de commande, calage des palonniers, zone morte et poussee, comme dans sim.evaluate."""
        e, d = self.env, self.S.data
        self.buf.append(np.array(q, float))
        c = self.buf.pop(0) + self.offs
        db = float(e.get("deadband", 0.0))
        if db > 0:
            upd = np.abs(c - self.applied) >= db
            self.applied = np.where(upd, c, self.applied)
            c = self.applied
        push = e.get("push")
        if push is not None:
            bid = self.S.model.body(sim.BASE_LINK).id
            on = push[0] <= self.t < push[0] + push[3]
            d.xfrc_applied[bid, 0] = push[1] if on else 0.0
            d.xfrc_applied[bid, 1] = push[2] if on else 0.0
        return c


# ------------------------------------------------------------------------------------------------ affichage
def options_scene(a):
    """MjvOption avec les drapeaux demandes (contacts, forces, transparent), ou None si aucun."""
    flags = [(a.contacts, mujoco.mjtVisFlag.mjVIS_CONTACTPOINT), (a.forces, mujoco.mjtVisFlag.mjVIS_CONTACTFORCE),
             (a.transparent, mujoco.mjtVisFlag.mjVIS_TRANSPARENT)]
    if not any(f for f, _ in flags):
        return None
    opt = mujoco.MjvOption()
    for f, nom in flags:
        if f:
            opt.flags[nom] = 1
    return opt


def regler_camera(cam, d, style, init=False):
    if init:
        cam.distance, cam.elevation, cam.azimuth = 1.6, -20, 135
        if style == "dessus":
            cam.distance, cam.elevation, cam.azimuth = 1.4, -89.9, 90
        cam.lookat[:] = d.qpos[0:3]
    elif style != "fixe":
        cam.lookat[:] = d.qpos[0:3]


def ajouter_sphere(scn, pos, rayon, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rayon, 0, 0]),
                        np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


class Marqueurs:
    """Dessins ajoutes a la scene : traces des pieds et centre de masse du robot (avec sa projection au sol)."""

    def __init__(self, a, L):
        self.traces, self.cdm, self.L = a.traces_pieds, a.centre_masse, L
        self.points = deque(maxlen=4 * 400)
        self.bid = L.S.model.body(sim.BASE_LINK).id

    def noter(self):
        if self.traces:
            for k, p in enumerate(self.L.S.foot_pos()):
                self.points.append((p.copy(), k))

    def vider(self):
        self.points.clear()

    def dessiner(self, scn):
        for p, k in self.points:
            ajouter_sphere(scn, p, 0.005, COULEURS_PATTES[k])
        if self.cdm:
            c = self.L.S.data.subtree_com[self.bid]
            ajouter_sphere(scn, c, 0.018, [0.9, 0.1, 0.1, 1])
            ajouter_sphere(scn, [c[0], c[1], 0.002], 0.012, [0.9, 0.1, 0.1, 0.8])

    def actif(self):
        return self.traces or self.cdm


class Journal:
    """Trace CSV : temps, position, angles du corps, angles articulaires et couples, a chaque pas de commande (20 ms)."""

    def __init__(self, L, mode):
        self.L, self.lignes = L, []
        self.fichier = RESULTS / f"trace_{mode}.csv"
        art = [f"{rc.LEG_NAMES[k]}_{n}" for k in range(4) for n in ("coxa", "femur", "tibia")]
        self.entete = (["t_s", "mode", "x_m", "y_m", "z_m", "roulis_deg", "tangage_deg", "lacet_deg"]
                       + [f"q_{a}_rad" for a in art] + [f"couple_{a}_Nm" for a in art])

    def noter(self, t, mode):
        S, d = self.L.S, self.L.S.data
        rpy = np.degrees(sim.quat_to_rpy(d.qpos[3:7]))
        q = [d.qpos[S.geo.qadr[k][j]] for k in range(4) for j in range(3)]
        self.lignes.append([round(t, 4), mode, *d.qpos[0:3], *rpy, *q, *d.actuator_force[S.act_flat]])

    def ecrire(self):
        RESULTS.mkdir(exist_ok=True)
        with open(self.fichier, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(self.entete)
            w.writerows(self.lignes)
        print(f"Trace CSV : {self.fichier} ({len(self.lignes)} lignes)")


# ------------------------------------------------------------------------------------------------ fenetre
# --- fermeture sure de la fenetre -------------------------------------------------------------------------------
# Quand on ferme la fenetre (croix), le fil du viewer MuJoCo appelle simulate.destroy() SANS attendre que notre boucle
# ait relache son verrou : relacher ou prendre ensuite ce verrou detruit fait planter Python (code 139,
# « access violation » sur « with v.lock() »). Remede : destroy() attend un verrou Python (GARDE) que la boucle tient
# chaque fois qu'elle touche au viewer, et marque le viewer comme detruit. Rien ne change dans la simulation.
GARDE = threading.Lock()


def installer_garde_viewer():
    import mujoco.viewer as mv
    if getattr(mv._Simulate, "_garde", False):
        return

    class SimulateGarde(mv._Simulate):
        _garde = True

        def destroy(self):
            with GARDE:
                self.detruit = True
                super().destroy()

    mv._Simulate = SimulateGarde


def viewer_vivant(v):
    """A appeler en tenant GARDE : vrai si le viewer existe encore et n'est pas en train de se fermer."""
    sim_ = v._sim()
    return sim_ is not None and not getattr(sim_, "detruit", False) and v.is_running()


def fenetre(x_impose=None, vitesse=1.0, mode="avant", a=None):
    import mujoco.viewer
    a = a or options().parse_args([])
    L = Lecteur(mode, x_impose, **reglages_lecteur(a))
    L.poser()
    S, m, d, dt_c = L.S, L.S.model, L.S.data, L.dt_c
    if L.env is not None:
        print("Monde :", texte_env(L.env))
    touches = deque()                                   # rempli par le viewer, vide par la boucle principale
    installer_garde_viewer()
    print("Ouverture de la fenetre MuJoCo... (souris : tourner / zoomer ; fermer la fenetre pour arreter)", flush=True)
    print(AIDE_TOUCHES, flush=True)
    t_ouv = time.time()
    try:
        fils_avant = set(threading.enumerate())
        v = mujoco.viewer.launch_passive(m, d, key_callback=touches.append)
        fils_viewer = [f for f in threading.enumerate() if f not in fils_avant]     # fil qui dessine la fenetre
    except Exception as e:
        print("ERREUR : la fenetre MuJoCo n'a pas pu s'ouvrir :", repr(e))
        print("Essaie : python -m mujoco.viewer   (si cette commande echoue aussi, le probleme vient d'OpenGL / du pilote video).")
        print("En attendant : python -m analysis.voir_v3 --video   ecrit un film .gif dans films/.")
        return
    groupes = v.opt.geomgroup.copy()     # les touches 0-5 du viewer natif masquent des groupes : on les garde affiches
    opt = options_scene(a)
    marq = Marqueurs(a, L)
    journal = Journal(L, mode) if a.csv else None
    mes = Mesure(d)
    etat = dict(mode=mode, i=0, t=0.0, t_mode=0.0, pause=False, vitesse=float(np.clip(vitesse, *VITESSES)))
    trans = deque()                                     # consignes de la transition douce en cours
    q_cmd = L.table[0].copy()
    horloge = [time.time(), 0.0]                         # (temps reel, temps simule) de reference pour la cadence

    def changer(nouveau):
        nonlocal mes
        trans.clear()
        if nouveau == "arret":
            trans.extend(raccord(q_cmd, L.q_repos, T_VERS_REPOS + T_VERS_MARCHE, dt_c))
        else:
            if nouveau != L.mode:
                L.charger(nouveau)
            trans.extend(raccord(q_cmd, L.q_repos, T_VERS_REPOS, dt_c))
            trans.extend([L.q_repos] * int(round(T_REPOS / dt_c)))
            trans.extend(raccord(L.q_repos, L.table[0], T_VERS_MARCHE, dt_c))
            etat["i"] = 0
        etat["mode"], etat["t_mode"] = nouveau, etat["t"]
        mes = Mesure(d)
        horloge[:] = [time.time(), etat["t"]]           # la construction de la table a pu prendre du temps
        print(f"-> mode {nouveau}", flush=True)

    def traiter(k):
        nonlocal mes, q_cmd
        if k in TOUCHES_MODE:
            changer(TOUCHES_MODE[k])
        elif k in PLUS or k in MOINS:
            f = 1.25 if k in PLUS else 1 / 1.25
            etat["vitesse"] = float(np.clip(etat["vitesse"] * f, *VITESSES))
            horloge[:] = [time.time(), etat["t"]]
            print(f"vitesse de simulation x{etat['vitesse']:.2f}", flush=True)
        elif k == ESPACE:
            etat["pause"] = not etat["pause"]
            horloge[:] = [time.time(), etat["t"]]
            print("pause" if etat["pause"] else "reprise", flush=True)
        elif k == TOUCHE_R:
            trans.clear()
            if etat["mode"] == "arret":
                L.poser(L.q_repos, L.feet_repos)
                q_cmd = L.q_repos.copy()
            else:
                L.poser()
                q_cmd = L.table[0].copy()
            etat["i"], etat["t"], etat["t_mode"] = 0, 0.0, 0.0
            horloge[:] = [time.time(), 0.0]
            mes = Mesure(d)
            marq.vider()
            print("robot reinitialise", flush=True)

    try:
        regler_camera(v.cam, d, a.camera, init=True)
        if opt is not None:
            v.opt.flags[:] = opt.flags
        n_img = 0
        while True:                                 # sortie : viewer_vivant() faux (fenetre fermee)
            while touches:
                traiter(touches.popleft())
            if not etat["pause"]:
                if trans:
                    q = trans.popleft()
                elif etat["mode"] == "arret":
                    q = L.q_repos
                else:
                    q = L.table[etat["i"] % len(L.table)]
                    etat["i"] += 1
                L.pas(q)
                mes.suivre(d)
                q_cmd = q
                etat["t"] += dt_c
                marq.noter()
                if journal:
                    journal.noter(etat["t"], etat["mode"])
            with GARDE:                             # le viewer ne peut pas etre detruit pendant ce bloc
                if not viewer_vivant(v):
                    break
                with v.lock():
                    v.opt.geomgroup[:] = groupes
                    regler_camera(v.cam, d, a.camera)
                    if marq.actif():
                        v.user_scn.ngeom = 0
                        marq.dessiner(v.user_scn)
                    if n_img % 10 == 0:
                        dp, dyaw, du = mes.valeurs(d, etat["t"] - etat["t_mode"])
                        v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      "Mode\nTemps simule\nVitesse simulation\nVitesse x (depuis le mode)\nLacet (depuis le mode)",
                                      f"{etat['mode']}{' (pause)' if etat['pause'] else ''}\n{etat['t']:.1f} s\n"
                                      f"x{etat['vitesse']:.2f}\n{1000 * dp[0] / du:+.1f} mm/s\n{np.degrees(dyaw) / du:+.2f} deg/s"),
                                     (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                      "1 avant  2 arriere  3 rot. gauche  4 rot. droite  0 arret",
                                      "+/- vitesse  espace pause  R reinit.  C contacts  F forces  T transparent")])
                v.sync()
            n_img += 1
            if etat["pause"]:
                time.sleep(0.02)
                continue
            retard = horloge[0] + (etat["t"] - horloge[1]) / etat["vitesse"] - time.time()
            if retard > 0:
                time.sleep(retard)
    finally:
        with GARDE:                # fermeture par le programme seulement si la fenetre existe encore
            if viewer_vivant(v):
                v.close()
        # attendre que le fil du viewer ait fini de detruire la fenetre : quitter Python pendant ce temps
        # (glfw.terminate a la sortie) faisait aussi planter le programme (code 139) APRES la fermeture.
        for f in fils_viewer:
            f.join(timeout=10)
    print(mes.texte(d, etat["t"] - etat["t_mode"], etat["mode"]))
    if journal:
        journal.ecrire()
    if time.time() - t_ouv < 3:
        print("ATTENTION : la fenetre s'est fermee en moins de 3 s. Si tu ne l'as pas fermee toi-meme, "
              "essaie : python -m mujoco.viewer   puis, si ca echoue, utilise --video.")
    else:
        print("Fenetre fermee.")


# ------------------------------------------------------------------------------------------------ film et mesures
def nom_film(mode, ext=".gif"):
    base = "marche_v3" if mode == "avant" else f"marche_v3_{mode}"
    return base + ("_perimetre" if gait_v3.phases.__name__ == "ph" else "") + ext


def video(x_impose=None, fichier=None, fps=20, mode="avant", a=None, filmer=True):
    """Joue la recette sans fenetre ; ecrit un GIF dans films/ si filmer, sinon mesure seulement (--mesures)."""
    a = a or options().parse_args([])
    L = Lecteur(mode, x_impose, **reglages_lecteur(a))
    L.poser()
    m, d = L.S.model, L.S.data
    if L.env is not None:
        print("Monde :", texte_env(L.env))
    mes = Mesure(d)
    marq = Marqueurs(a, L)
    journal = Journal(L, mode) if a.csv else None
    n_pas = len(L.table) if a.duree is None else int(round(a.duree / L.dt_c))
    if filmer:
        ext = ".mp4" if getattr(a, "mp4", False) else ".gif"
        fichier = FILMS / (fichier or nom_film(mode, ext))      # tous les films vont dans films/
        if fichier.suffix.lower() != ext:
            fichier = fichier.with_suffix(ext)
        FILMS.mkdir(exist_ok=True)
        import imageio
        larg, haut = a.resolution
        if larg > m.vis.global_.offwidth or haut > m.vis.global_.offheight:     # tampon d'image hors ecran
            m.vis.global_.offwidth, m.vis.global_.offheight = max(larg, m.vis.global_.offwidth), max(haut, m.vis.global_.offheight)
        r = mujoco.Renderer(m, haut, larg)
        cam = mujoco.MjvCamera()
        regler_camera(cam, d, a.camera, init=True)
        opt = options_scene(a)
        frames, every = [], max(1, int(round(1.0 / (fps * L.dt_c))))
    for i in range(n_pas):
        L.pas(L.table[i % len(L.table)])
        mes.suivre(d)
        marq.noter()
        if journal:
            journal.noter((i + 1) * L.dt_c, mode)
        if filmer and i % every == 0:
            regler_camera(cam, d, a.camera)
            if opt is None:
                r.update_scene(d, cam)
            else:
                r.update_scene(d, cam, scene_option=opt)
            if marq.actif():
                marq.dessiner(r.scene)
            frames.append(r.render().copy())
    print(mes.texte(d, n_pas * L.dt_c, mode))
    if journal:
        journal.ecrire()
    if filmer:
        if fichier.suffix.lower() == ".mp4":      # H.264 (imageio-ffmpeg) : lisible par Windows, PowerPoint, navigateurs
            fps_reel = 1.0 / (every * L.dt_c)     # une image toutes les every*dt_c s simulees : lecture en temps reel
            imageio.mimsave(str(fichier), frames, fps=fps_reel, codec="libx264", quality=8,
                            pixelformat="yuv420p", macro_block_size=16)
        else:
            imageio.mimsave(str(fichier), frames, duration=1.0 / fps, loop=0)
        print("Ecrit :", fichier, f"({len(frames)} images)")


# ------------------------------------------------------------------------------------------------ ligne de commande
def resolution(s):
    try:
        larg, haut = (int(v) for v in s.lower().split("x"))
        return larg, haut
    except ValueError:
        raise argparse.ArgumentTypeError("format attendu : LARGEURxHAUTEUR, par exemple 640x480")


def vitesse_sim(s):
    v = float(s)
    if not VITESSES[0] <= v <= VITESSES[1]:
        raise argparse.ArgumentTypeError(f"vitesse entre {VITESSES[0]} et {VITESSES[1]}")
    return v


def ajouter_options(p, recette_cli=True):
    """Options communes a voir_v3 et voir_resultats (recette, environnement, simulation, affichage, sorties)."""
    g = p.add_argument_group("Recette")
    if recette_cli:
        g.add_argument("--recette", nargs=9, type=float, metavar=("T", "beta", "u_L", "A", "h", "dH", "dR", "m*", "kappa"),
                       help="les 9 genes (s, -, -, m, m, m, m, m, -) ; defaut : recette optimisee de la campagne G1")
        g.add_argument("--marche0", action="store_true",
                       help="marche 0 ecrite a la main (gait_v3.BASE ; lente en rotation) au lieu de la recette optimisee")
    g.add_argument("--T", type=float, help="periode du cycle (s), remplace ce seul gene")
    g.add_argument("--beta", type=float, help="facteur de service (0,76 a 0,92), remplace ce seul gene")
    g.add_argument("--A", type=float, help="longueur de pas (m, ex. 0.060), remplace ce seul gene")
    g.add_argument("--h", type=float, help="hauteur de pas (m, ex. 0.030), remplace ce seul gene")
    g.add_argument("--ordre", choices=["mcghee", "perimetre"], default="mcghee",
                   help="ordre de levee : mcghee (ArG, AvG, ArD, AvD ; defaut) ou perimetre (AvG, ArG, ArD, AvD)")
    g = p.add_argument_group("Compensations de la recette")
    g.add_argument("--sans-souplesse", action="store_true", help="sans compensation de la souplesse des servos (kappa = 0)")
    g.add_argument("--sans-balancement", action="store_true", help="sans deplacement du corps (use_shift = False)")
    g = p.add_argument_group("Environnement (meme format que les mondes des campagnes ; defaut : monde nominal)")
    g.add_argument("--pente", type=float, metavar="DEG", help="inclinaison du sol (deg)")
    g.add_argument("--direction-pente", type=float, default=0.0, metavar="DEG",
                   help="direction vers laquelle le sol DESCEND (0 = vers l'avant du robot, 90 = vers sa gauche ; defaut 0)")
    g.add_argument("--poussee", type=float, metavar="N", help=f"poussee horizontale sur le corps (N) pendant {DUREE_POUSSEE} s")
    g.add_argument("--direction-poussee", type=float, default=90.0, metavar="DEG",
                   help="direction de la poussee (0 = vers l'avant, 90 = vers la gauche ; defaut 90)")
    g.add_argument("--instant-poussee", type=float, default=3.0, metavar="S", help="instant de la poussee (s ; defaut 3)")
    g.add_argument("--decalage-cdm", type=float, nargs=2, metavar=("MM_X", "MM_Y"), help="decalage du centre de masse (mm)")
    g.add_argument("--zone-morte", type=float, metavar="DEG", help="zone morte des servos (deg)")
    g.add_argument("--charge", action="store_true", help=f"charge utile du CdC ({1000 * rc.PAYLOAD_MASS:.0f} g)")
    g.add_argument("--frottement", type=float, metavar="MU", help=f"coefficient de frottement du sol (defaut {rc.FLOOR_FRICTION})")
    g.add_argument("--seed", type=int, metavar="N",
                   help="monde tire au hasard comme dans les campagnes (sample_env_v2, graine N) ; les options ci-dessus le modifient")
    g = p.add_argument_group("Simulation")
    g.add_argument("--vitesse", type=vitesse_sim, default=None, metavar="X",
                   help=f"vitesse de la fenetre ({VITESSES[0]} a {VITESSES[1]} ; defaut 1 ; --lent = 0,5)")
    g.add_argument("--lent", action="store_true", help="fenetre 2x plus lente")
    g.add_argument("--duree", type=float, metavar="S", help="duree simulee du film ou des mesures (s ; defaut : un parcours)")
    g.add_argument("--pas", type=float, default=2.0, metavar="MS", help="pas de temps de la physique (ms ; defaut 2)")
    g.add_argument("--kp", type=float, metavar="X", help=f"raideur des servos simules (N.m/rad ; defaut {rc.KP}) ; "
                                                          "la compensation de la recette garde k_p du modele")
    g = p.add_argument_group("Affichage")
    g.add_argument("--contacts", action="store_true", help="points de contact (touche C dans la fenetre)")
    g.add_argument("--forces", action="store_true", help="forces de contact (touche F)")
    g.add_argument("--transparent", action="store_true", help="robot transparent (touche T)")
    g.add_argument("--centre-masse", action="store_true", help="centre de masse du robot (rouge) et sa projection au sol")
    g.add_argument("--traces-pieds", action="store_true", help="traces des 4 pieds (1 bleu, 2 orange, 3 vert, 4 jaune)")
    g.add_argument("--camera", choices=["suivre", "fixe", "dessus"], default="suivre",
                   help="suivre le robot (defaut), camera fixe, ou vue de dessus qui suit")
    g = p.add_argument_group("Sorties")
    g.add_argument("--video", action="store_true", help="ecrit un GIF dans films/ au lieu d'ouvrir la fenetre")
    g.add_argument("--gif", action="store_true", help="identique a --video")
    g.add_argument("--mp4", action="store_true", help="ecrit une video MP4 (H.264) au lieu d'un GIF (necessite imageio-ffmpeg)")
    g.add_argument("--fps", type=int, default=20, metavar="N", help="images par seconde du GIF (defaut 20)")
    g.add_argument("--resolution", type=resolution, default=(640, 480), metavar="LxH", help="taille du GIF (defaut 640x480)")
    g.add_argument("--csv", action="store_true", help="ecrit results/trace_<mode>.csv (position, lacet, angles, couples / 20 ms)")
    g.add_argument("--mesures", action="store_true", help="sans fenetre ni film : simule et affiche les mesures")
    g.add_argument("--fitness", action="store_true", help="note officielle et regles depassees (seule, ou avec --video / --mesures)")
    return p


def options():
    p = argparse.ArgumentParser(prog="python -m analysis.voir_v3", description="Voir une marche V3 du vrai robot.",
                                epilog=AIDE_TOUCHES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(MODES), default="avant",
                   help="avant (defaut), arriere, rotation (a gauche) ou rotation_droite")
    return ajouter_options(p)


def genes_cli(a):
    genes = {i: getattr(a, n) for n, i in GENES.items() if getattr(a, n) is not None}
    if a.sans_souplesse:
        genes[8] = 0.0
    return genes


def reglages_lecteur(a):
    return dict(genes=genes_cli(a), env=environnement(a), timestep=a.pas / 1000, kp=a.kp, use_shift=not a.sans_balancement)


def lancer(a, x_impose=None, fichier=None):
    """Execute les options : ordre des pattes, puis fenetre / film / mesures, et la note officielle si demandee."""
    global MARCHE0
    MARCHE0 = bool(getattr(a, "marche0", False))
    if a.ordre == "perimetre":
        ordre_perimetre()
    if a.fitness:
        x = recette(a.mode, x_impose, genes_cli(a))
        note_officielle(x, a.mode, environnement(a), a.kp, not a.sans_balancement)
        print()
    if a.video or a.gif or a.mp4:
        video(x_impose, fichier=fichier, fps=a.fps, mode=a.mode, a=a)
    elif a.mesures:
        video(x_impose, mode=a.mode, a=a, filmer=False)
    elif not a.fitness:                 # --fitness seul : la note, sans fenetre
        fenetre(x_impose, vitesse=a.vitesse or (0.5 if a.lent else 1.0), mode=a.mode, a=a)


if __name__ == "__main__":
    a = options().parse_args()
    lancer(a, a.recette)
