"""Voir la marche complete de la V3.
[famille : analysis (statistiques, figures, visualisation)]

Usage (depuis la racine du projet) :
    python -m analysis.voir_v3                  -> fenetre 3D en direct (souris : tourner / zoomer ; fermer = arreter)
    python -m analysis.voir_v3 --lent           -> la meme chose, 2x plus lent
    python -m analysis.voir_v3 --video          -> ecrit films/marche_v3.gif (sans fenetre)
    python -m analysis.voir_v3 --ordre perimetre  -> ordre avant G -> arriere G -> arriere D -> avant D (au lieu de McGhee-Frank)
    python -m analysis.voir_v3 --recette T beta u_L A h dH dR m* kappa    (valeurs en s, -, -, m, m, m, m, m, -)
Par defaut : la marche 0 de la V3 (gait_v3.BASE). Exemple (T, beta, u_L du tome 3 ; A, h, m* = valeurs d'essai) :
    python -m analysis.voir_v3 --recette 3.32 0.825 0.46 0.040 0.025 0 0 0.010 1.0
"""
import sys, time
import numpy as np
import mujoco
from simulation import sim
from gait import gait_v3
from fitness import fitness_v3
from robot import robot_config as rc
from robot.robot_config import FILMS, MODEL_PATH

URDF = MODEL_PATH


def ordre_perimetre():
    """Ordre en tournant autour du robot : avant gauche -> arriere gauche -> arriere droite -> avant droite.
    (convention A : 1 AvG, 2 AvD, 3 ArD, 4 ArG ; l'ordre de depart devient 1, 4, 3, 2)"""
    def ph(beta, u):
        L = gait_v3.lag_from_u(beta, u)
        return np.array([0.0, 0.5 + L, 0.5, L]) % 1.0, L
    gait_v3.phases = ph


def preparer(x, tours=3):
    S = sim.Simulator(URDF, timestep=0.002)
    ev = fitness_v3.EvaluatorV3(S)
    P = ev.plan(np.array(x, float))
    m, d = S.model, S.data
    n_sub = int(round(1.0 / (rc.CTRL_HZ * m.opt.timestep)))
    dt_c = n_sub * m.opt.timestep
    dur = P.duration()
    n_ctrl = int(round(dur / dt_c))
    traj = P.traj(S)
    feet = traj(np.arange(n_ctrl) * dt_c)
    table, _ = S.joint_targets(feet)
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
    print(f"Recette {dict(zip(gait_v3.NAMES, np.round(x, 4)))}")
    print(f"Duree d'un parcours : {dur:.1f} s ({P.T:.2f} s par cycle). Le film repete la table en boucle.")
    return S, table, n_sub, dt_c


def fenetre(x, vitesse=1.0):
    import mujoco.viewer
    S, table, n_sub, dt_c = preparer(x)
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
    if time.time() - t_ouv < 3:
        print("ATTENTION : la fenetre s'est fermee en moins de 3 s. Si tu ne l'as pas fermee toi-meme, "
              "essaie : python -m mujoco.viewer   puis, si ca echoue, utilise --video.")
    else:
        print("Fenetre fermee.")


def video(x, fichier=None, fps=20):
    fichier = fichier or ("marche_v3_perimetre.gif" if gait_v3.phases.__name__ == "ph" else "marche_v3.gif")
    fichier = FILMS / fichier                  # tous les films vont dans films/
    FILMS.mkdir(exist_ok=True)
    import imageio
    S, table, n_sub, dt_c = preparer(x)
    m, d = S.model, S.data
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
    print("Ecrit :", fichier, f"({len(frames)} images)")


if __name__ == "__main__":
    a = sys.argv[1:]
    x = gait_v3.BASE.copy()
    if "--ordre" in a and a[a.index("--ordre") + 1] == "perimetre":
        ordre_perimetre()
    if "--recette" in a:
        k = a.index("--recette")
        x = np.array([float(v) for v in a[k + 1:k + 10]])
    if "--video" in a:
        video(x)
    else:
        fenetre(x, vitesse=0.5 if "--lent" in a else 1.0)
