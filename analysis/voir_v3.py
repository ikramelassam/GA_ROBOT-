"""Voir la marche complete de la V3 (avant, arriere ou rotation sur place), et la piloter au clavier.
[famille : analysis (statistiques, figures, visualisation)]

Usage (depuis la racine du projet) :
    python -m analysis.voir_v3                    -> fenetre 3D en direct, marche avant (souris : tourner / zoomer ; fermer = arreter)
    python -m analysis.voir_v3 --mode rotation    -> rotation sur place a gauche (marche 0 lente : T = 4 s, beta = 0,88)
    python -m analysis.voir_v3 --mode arriere     -> marche arriere (A < 0, ordre des pattes inverse dans le temps)
    python -m analysis.voir_v3 --lent             -> la meme chose, 2x plus lent
    python -m analysis.voir_v3 --video            -> ecrit films/marche_v3.gif (films/marche_v3_<mode>.gif hors mode avant)
    python -m analysis.voir_v3 --ordre perimetre  -> ordre avant G -> arriere G -> arriere D -> avant D (au lieu de McGhee-Frank)
    python -m analysis.voir_v3 --recette T beta u_L A h dH dR m* kappa    (valeurs en s, -, -, m, m, m, m, m, -)
    python -m analysis.voir_v3 --help             -> toutes les options
Par defaut : la marche 0 de la V3 (gait_v3.BASE), ou la marche 0 lente (gait_v3.BASE_LENTE) en rotation.
Exemple (T, beta, u_L du tome 3 ; A, h, m* = valeurs d'essai) :
    python -m analysis.voir_v3 --recette 3.32 0.825 0.46 0.040 0.025 0 0 0.010 1.0
Mesures affichees (lues pendant le film) : vitesse en x, lacet, derive, points inatteignables.

Touches dans la fenetre (voir TOUCHES ci-dessous) : 1 avant, 2 arriere, 3 rotation a gauche, 4 rotation a droite,
0 arret (posture de repos REST_Q), + / - vitesse (pave numerique sur un clavier AZERTY), espace pause, R reinitialiser.
Chaque changement de mode passe en douceur par la posture de repos (aucun saut de consigne envoye aux servos).
"""
import argparse, time
from collections import deque
import numpy as np
import mujoco
from simulation import sim
from gait import gait_v3
from fitness import fitness_v3
from robot import robot_config as rc
from robot.robot_config import FILMS, MODEL_PATH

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
  espace pause   R reinitialiser le robot   souris : tourner / zoomer / deplacer la vue"""
T_VERS_REPOS, T_REPOS, T_VERS_MARCHE = 0.5, 0.25, 0.5     # transition douce (s)
VITESSES = (0.25, 2.0)                                     # bornes de la vitesse de simulation


def ordre_perimetre():
    """Ordre en tournant autour du robot : avant gauche -> arriere gauche -> arriere droite -> avant droite.
    (convention A : 1 AvG, 2 AvD, 3 ArD, 4 ArG ; l'ordre de depart devient 1, 4, 3, 2)"""
    def ph(beta, u):
        L = gait_v3.lag_from_u(beta, u)
        return np.array([0.0, 0.5 + L, 0.5, L]) % 1.0, L
    gait_v3.phases = ph


def recette(mode, x_impose=None):
    """Genes de la recette pour un mode : x_impose s'il est donne, sinon la marche 0 (lente en rotation)."""
    if x_impose is not None:
        x = np.array(x_impose, float)
    else:
        x = (gait_v3.BASE_LENTE if MODES[mode] == "rotation" else gait_v3.BASE).copy()
    if mode == "rotation_droite":
        x[3] = -abs(x[3])            # arc parcouru par le pied en sens horaire
    return x


def raccord(q_de, q_vers, duree, dt):
    """Consignes intermediaires (courbe en S, vitesse nulle aux deux bouts) de q_de a q_vers en 'duree' secondes."""
    n = max(1, int(round(duree / dt)))
    s = gait_v3.smoothstep5(np.arange(1, n + 1) / n)
    return [q_de + (q_vers - q_de) * si for si in s]


class Mesure:
    """Deplacement du corps entre deux instants : vitesse en x, lacet, derive (lecture seule de data.qpos)."""

    def __init__(self, d):
        self.p0 = d.qpos[0:3].copy()
        self.yaw0 = sim.quat_to_rpy(d.qpos[3:7])[2]

    def valeurs(self, d, duree):
        dp = d.qpos[0:3] - self.p0
        yaw = sim.quat_to_rpy(d.qpos[3:7])[2]
        dyaw = np.arctan2(np.sin(yaw - self.yaw0), np.cos(yaw - self.yaw0))
        return dp, dyaw, max(duree, 1e-9)

    def texte(self, d, duree, mode):
        dp, dyaw, duree = self.valeurs(d, duree)
        rot = MODES.get(mode) == "rotation"
        derive = np.hypot(dp[0], dp[1]) if rot else abs(dp[1])
        nom_derive = "derive du centre" if rot else "derive laterale"
        return (f"vitesse x = {1000 * dp[0] / duree:+.1f} mm/s | lacet = {np.degrees(dyaw) / duree:+.2f} deg/s | "
                f"{nom_derive} = {1000 * derive:.1f} mm en {duree:.1f} s")


class Lecteur:
    """Simulateur + recette du mode courant + table de consignes (boucle ouverte), commun a la fenetre et au film."""

    def __init__(self, mode="avant", x_impose=None):
        self.S = sim.Simulator(URDF, timestep=0.002)
        self.ev = fitness_v3.EvaluatorV3(self.S)
        m = self.S.model
        self.n_sub = int(round(1.0 / (rc.CTRL_HZ * m.opt.timestep)))
        self.dt_c = self.n_sub * m.opt.timestep
        self.x_impose = x_impose
        self.feet_repos = self.S.rest_feet_body()
        self.q_repos = self.S.joint_targets(self.feet_repos)[0]     # posture REST_Q, en consignes
        self.charger(mode)

    def charger(self, mode):
        """Construit la recette et la table du mode (sans toucher au robot)."""
        self.mode = mode
        self.x = recette(mode, self.x_impose)
        self.P = self.ev.plan(self.x, mode=MODES[mode])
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
        for _ in range(int(0.5 / self.dt_c)):
            S._apply(q0)
            mujoco.mj_step(m, d, nstep=self.n_sub)

    def pas(self, q):
        """Un pas de commande (20 ms) : applique la consigne q puis avance la physique."""
        self.S._apply(q)
        mujoco.mj_step(self.S.model, self.S.data, nstep=self.n_sub)


def fenetre(x_impose=None, vitesse=1.0, mode="avant"):
    import mujoco.viewer
    L = Lecteur(mode, x_impose)
    L.poser()
    S, m, d, dt_c = L.S, L.S.model, L.S.data, L.dt_c
    touches = deque()                                   # rempli par le viewer, vide par la boucle principale
    print("Ouverture de la fenetre MuJoCo... (souris : tourner / zoomer ; fermer la fenetre pour arreter)", flush=True)
    print(AIDE_TOUCHES, flush=True)
    t_ouv = time.time()
    try:
        v = mujoco.viewer.launch_passive(m, d, key_callback=touches.append)
    except Exception as e:
        print("ERREUR : la fenetre MuJoCo n'a pas pu s'ouvrir :", repr(e))
        print("Essaie : python -m mujoco.viewer   (si cette commande echoue aussi, le probleme vient d'OpenGL / du pilote video).")
        print("En attendant : python -m analysis.voir_v3 --video   ecrit un film .gif dans films/.")
        return
    groupes = v.opt.geomgroup.copy()     # les touches 0-5 du viewer natif masquent des groupes : on les garde affiches
    mes = Mesure(d)
    etat = dict(mode=mode, marche=mode, i=0, t=0.0, t_mode=0.0, pause=False, vitesse=vitesse)
    trans = deque()                                     # consignes de la transition douce en cours
    q_cmd = L.table[0].copy()

    def changer(nouveau):
        nonlocal mes, q_cmd
        trans.clear()
        if nouveau == "arret":
            trans.extend(raccord(q_cmd, L.q_repos, T_VERS_REPOS + T_VERS_MARCHE, dt_c))
        else:
            if nouveau != L.mode:
                L.charger(nouveau)
            trans.extend(raccord(q_cmd, L.q_repos, T_VERS_REPOS, dt_c))
            trans.extend([L.q_repos] * int(round(T_REPOS / dt_c)))
            trans.extend(raccord(L.q_repos, L.table[0], T_VERS_MARCHE, dt_c))
            etat["marche"], etat["i"] = nouveau, 0
        etat["mode"], etat["t_mode"] = nouveau, etat["t"]
        mes = Mesure(d)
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
            print("robot reinitialise", flush=True)

    horloge = [time.time(), 0.0]                         # (temps reel, temps simule) de reference pour la cadence
    with v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.6, -20, 135
        n_img = 0
        while v.is_running():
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
                q_cmd = q
                etat["t"] += dt_c
            with v.lock():
                v.opt.geomgroup[:] = groupes
                v.cam.lookat[:] = d.qpos[0:3]
                if n_img % 10 == 0:
                    dp, dyaw, du = mes.valeurs(d, etat["t"] - etat["t_mode"])
                    v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "Mode\nTemps simule\nVitesse simulation\nVitesse x (depuis le mode)\nLacet (depuis le mode)",
                                  f"{etat['mode']}{' (pause)' if etat['pause'] else ''}\n{etat['t']:.1f} s\n"
                                  f"x{etat['vitesse']:.2f}\n{1000 * dp[0] / du:+.1f} mm/s\n{np.degrees(dyaw) / du:+.2f} deg/s"),
                                 (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  "1 avant  2 arriere  3 rot. gauche  4 rot. droite  0 arret",
                                  "+/- vitesse  espace pause  R reinit.")])
            v.sync()
            n_img += 1
            if etat["pause"]:
                time.sleep(0.02)
                continue
            retard = horloge[0] + (etat["t"] - horloge[1]) / etat["vitesse"] - time.time()
            if retard > 0:
                time.sleep(retard)
    print(mes.texte(d, etat["t"] - etat["t_mode"], etat["mode"]))
    if time.time() - t_ouv < 3:
        print("ATTENTION : la fenetre s'est fermee en moins de 3 s. Si tu ne l'as pas fermee toi-meme, "
              "essaie : python -m mujoco.viewer   puis, si ca echoue, utilise --video.")
    else:
        print("Fenetre fermee.")


def nom_film(mode):
    base = "marche_v3" if mode == "avant" else f"marche_v3_{mode}"
    return base + ("_perimetre.gif" if gait_v3.phases.__name__ == "ph" else ".gif")


def video(x_impose=None, fichier=None, fps=20, mode="avant"):
    fichier = FILMS / (fichier or nom_film(mode))      # tous les films vont dans films/
    FILMS.mkdir(exist_ok=True)
    import imageio
    L = Lecteur(mode, x_impose)
    L.poser()
    m, d = L.S.model, L.S.data
    mes = Mesure(d)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 1.6, -20, 135
    frames, every = [], max(1, int(round(1.0 / (fps * L.dt_c))))
    for i in range(len(L.table)):
        L.pas(L.table[i])
        if i % every == 0:
            cam.lookat[:] = d.qpos[0:3]
            r.update_scene(d, cam)
            frames.append(r.render().copy())
    imageio.mimsave(str(fichier), frames, duration=1.0 / fps, loop=0)
    print(mes.texte(d, len(L.table) * L.dt_c, mode))
    print("Ecrit :", fichier, f"({len(frames)} images)")


def options():
    p = argparse.ArgumentParser(prog="python -m analysis.voir_v3", description="Voir une marche V3 du vrai robot.",
                                epilog=AIDE_TOUCHES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(MODES), default="avant",
                   help="avant (defaut), arriere, rotation (a gauche) ou rotation_droite")
    p.add_argument("--recette", nargs=9, type=float, metavar=("T", "beta", "u_L", "A", "h", "dH", "dR", "m*", "kappa"),
                   help="les 9 genes (s, -, -, m, m, m, m, m, -) ; defaut : marche 0 (lente en rotation)")
    p.add_argument("--ordre", choices=["mcghee", "perimetre"], default="mcghee", help="ordre de levee des pattes")
    p.add_argument("--lent", action="store_true", help="fenetre 2x plus lente")
    p.add_argument("--video", action="store_true", help="ecrit un GIF dans films/ au lieu d'ouvrir la fenetre")
    return p


if __name__ == "__main__":
    a = options().parse_args()
    if a.ordre == "perimetre":
        ordre_perimetre()
    if a.video:
        video(a.recette, mode=a.mode)
    else:
        fenetre(a.recette, vitesse=0.5 if a.lent else 1.0, mode=a.mode)
