"""Voir la marche complete de la V3 (avant, arriere ou rotation sur place).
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
"""
import argparse, time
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


def preparer(x, mode="avant"):
    """Simulateur, table de consignes de la recette, et robot pose a la premiere ligne de la table."""
    S = sim.Simulator(URDF, timestep=0.002)
    ev = fitness_v3.EvaluatorV3(S)
    P = ev.plan(np.array(x, float), mode=MODES[mode])
    m, d = S.model, S.data
    n_sub = int(round(1.0 / (rc.CTRL_HZ * m.opt.timestep)))
    dt_c = n_sub * m.opt.timestep
    dur = P.duration()
    n_ctrl = int(round(dur / dt_c))
    traj = P.traj(S)
    feet = traj(np.arange(n_ctrl) * dt_c)
    table, unreach = S.joint_targets(feet)
    # pose initiale = premiere ligne de la table
    mujoco.mj_resetData(m, d)
    q0 = table[0]
    d.qpos[2] = -np.min(feet[0][:, 2]) + S.geo.foot_r + 0.003
    for k in range(4):
        for j in range(3):
            d.qpos[S.geo.qadr[k][j]] = q0[k, j]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.5 / dt_c)):
        S._apply(q0)
        mujoco.mj_step(m, d, nstep=n_sub)
    print(f"Mode : {mode}")
    print(f"Recette {dict(zip(gait_v3.NAMES, np.round(x, 4)))}")
    print(f"Duree d'un parcours : {dur:.1f} s ({P.T:.2f} s par cycle). Le film repete la table en boucle.")
    print(f"Points inatteignables : {unreach} sur {table.shape[0] * 4} (pieds x pas de commande)")
    return S, table, n_sub, dt_c


class Mesure:
    """Deplacement du corps entre deux instants : vitesse en x, lacet, derive (lecture seule de data.qpos)."""

    def __init__(self, d):
        self.p0 = d.qpos[0:3].copy()
        self.yaw0 = sim.quat_to_rpy(d.qpos[3:7])[2]

    def texte(self, d, duree, mode):
        dp = d.qpos[0:3] - self.p0
        yaw = sim.quat_to_rpy(d.qpos[3:7])[2]
        dyaw = np.arctan2(np.sin(yaw - self.yaw0), np.cos(yaw - self.yaw0))
        duree = max(duree, 1e-9)
        derive = np.hypot(dp[0], dp[1]) if MODES[mode] == "rotation" else abs(dp[1])
        nom_derive = "derive du centre" if MODES[mode] == "rotation" else "derive laterale"
        return (f"vitesse x = {1000 * dp[0] / duree:+.1f} mm/s | lacet = {np.degrees(dyaw) / duree:+.2f} deg/s | "
                f"{nom_derive} = {1000 * derive:.1f} mm en {duree:.1f} s")


def fenetre(x, vitesse=1.0, mode="avant"):
    import mujoco.viewer
    S, table, n_sub, dt_c = preparer(x, mode)
    m, d = S.model, S.data
    print("Ouverture de la fenetre MuJoCo... (souris : tourner / zoomer ; fermer la fenetre pour arreter)", flush=True)
    t_ouv = time.time()
    try:
        v = mujoco.viewer.launch_passive(m, d)
    except Exception as e:
        print("ERREUR : la fenetre MuJoCo n'a pas pu s'ouvrir :", repr(e))
        print("Essaie : python -m mujoco.viewer   (si cette commande echoue aussi, le probleme vient d'OpenGL / du pilote video).")
        print("En attendant : python -m analysis.voir_v3 --video   ecrit un film .gif dans films/.")
        return
    mes = Mesure(d)
    with v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.6, -20, 135
        i, t0 = 0, time.time()
        while v.is_running():
            S._apply(table[i % len(table)])
            mujoco.mj_step(m, d, nstep=n_sub)
            v.cam.lookat[:] = d.qpos[0:3]
            v.sync()
            i += 1
            retard = (i * dt_c / vitesse) - (time.time() - t0)
            if retard > 0:
                time.sleep(retard)
    print(mes.texte(d, i * dt_c, mode))
    if time.time() - t_ouv < 3:
        print("ATTENTION : la fenetre s'est fermee en moins de 3 s. Si tu ne l'as pas fermee toi-meme, "
              "essaie : python -m mujoco.viewer   puis, si ca echoue, utilise --video.")
    else:
        print("Fenetre fermee.")


def nom_film(mode):
    base = "marche_v3" if mode == "avant" else f"marche_v3_{mode}"
    return base + ("_perimetre.gif" if gait_v3.phases.__name__ == "ph" else ".gif")


def video(x, fichier=None, fps=20, mode="avant"):
    fichier = FILMS / (fichier or nom_film(mode))      # tous les films vont dans films/
    FILMS.mkdir(exist_ok=True)
    import imageio
    S, table, n_sub, dt_c = preparer(x, mode)
    m, d = S.model, S.data
    mes = Mesure(d)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 1.6, -20, 135
    frames, every = [], max(1, int(round(1.0 / (fps * dt_c))))
    for i in range(len(table)):
        S._apply(table[i])
        mujoco.mj_step(m, d, nstep=n_sub)
        if i % every == 0:
            cam.lookat[:] = d.qpos[0:3]
            r.update_scene(d, cam)
            frames.append(r.render().copy())
    imageio.mimsave(str(fichier), frames, duration=1.0 / fps, loop=0)
    print(mes.texte(d, len(table) * dt_c, mode))
    print("Ecrit :", fichier, f"({len(frames)} images)")


def options():
    p = argparse.ArgumentParser(prog="python -m analysis.voir_v3", description="Voir une marche V3 du vrai robot.",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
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
    x = recette(a.mode, a.recette)
    if a.video:
        video(x, mode=a.mode)
    else:
        fenetre(x, vitesse=0.5 if a.lent else 1.0, mode=a.mode)
