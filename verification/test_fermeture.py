# Test de fermeture de la vraie fenetre (plantage code 139) :
#   for i in $(seq 1 20); do python -m verification.test_fermeture $i; echo $?; done   (0 partout = OK)
# Ouvre une vraie fenetre et la ferme comme la croix (glfw : demande de fermeture de la fenetre) a un instant au hasard.
import random, sys, threading, time, glfw, mujoco, mujoco.viewer
from analysis import voir_v3
voir_v3.print = lambda *a, **k: None
graine = int(sys.argv[1]) if len(sys.argv) > 1 else 0; random.seed(graine)
vrai = mujoco.viewer.launch_passive
def lancer(*a, **k):
    h = vrai(*a, **k)
    def croix():
        sim = h._sim()
        if sim is not None:
            sim.exit()            # meme chemin que la croix : la boucle de rendu sort, puis destroy()
    threading.Timer(random.uniform(1.5, 4.0), croix).start()
    return h
mujoco.viewer.launch_passive = lancer
voir_v3.fenetre(mode="rotation")
sys.stdout.write(f"essai {graine} OK\n")
