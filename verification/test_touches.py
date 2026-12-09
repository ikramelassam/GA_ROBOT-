"""Test des touches de voir_v3 SANS ouvrir de fenetre : une fausse fenetre 'appuie' sur des touches a des instants
donnes, et on verifie (1) que chaque mode est bien atteint, (2) qu'aucune consigne ne saute brutalement d'un pas a l'autre
(sauf a la touche R, qui teleporte volontairement le robot a sa pose de depart et l'y stabilise 0,5 s).
Usage (depuis la racine) : python -m verification.test_touches"""
import contextlib, time
import numpy as np
import mujoco
from analysis import voir_v3

SCENARIO = {150: 51, 700: 48, 900: 49, 1300: 50, 1700: 52, 2100: 82, 2150: 334, 2160: 32, 2170: 32, 2300: 333}
N_IMAGES = 2600
consignes, modes, textes = [], [], []


class FausseFenetre:
    def __init__(self, m, d, key_callback):
        self.cb, self.n = key_callback, 0
        self.opt, self.cam = mujoco.MjvOption(), mujoco.MjvCamera()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def is_running(self):
        if self.n in SCENARIO:
            self.cb(SCENARIO[self.n])
        self.n += 1
        return self.n <= N_IMAGES
    def lock(self): return contextlib.nullcontext()
    def set_texts(self, t): textes.append(t)
    def sync(self): pass
    def close(self): pass
    def _sim(self): return self


mujoco.viewer = __import__("mujoco.viewer").viewer
mujoco.viewer.launch_passive = lambda m, d, key_callback=None, **k: FausseFenetre(m, d, key_callback)
time.sleep = lambda s: None                       # pas d'attente : le test tourne aussi vite que possible
pas_origine = voir_v3.Lecteur.pas
def pas_espion(self, q):
    consignes.append(np.array(q, float).copy())
    pas_origine(self, q)
voir_v3.Lecteur.pas = pas_espion
poser_origine = voir_v3.Lecteur.poser
resets = []                                       # indices ou le robot est reinitialise (touche R)
def poser_espion(self, *a, **k):
    resets.append(len(consignes))
    poser_origine(self, *a, **k)
voir_v3.Lecteur.poser = poser_espion

voir_v3.fenetre(mode="avant")
Q = np.array(consignes)
saut = np.abs(np.diff(Q, axis=0)).max(axis=(1, 2))
for r in resets[1:]:                              # le premier poser = pose initiale, les suivants = touche R
    saut[r - 1] = 0.0                             # pas de comparaison entre avant et apres la teleportation
# reference : le plus grand saut de consigne de la marche elle-meme (table jouee en boucle)
L = voir_v3.Lecteur("avant")
tab = np.concatenate([L.table, L.table[:1]])
ref = max(np.abs(np.diff(tab, axis=0)).max(), max(np.abs(np.diff(np.concatenate([voir_v3.Lecteur(mo).table] * 2), axis=0)).max()
                                                   for mo in ("arriere", "rotation", "rotation_droite")))
print(f"pas de commande joues : {len(Q)} ; plus grand saut de consigne : {np.degrees(saut.max()):.2f} deg "
      f"(plus grand saut dans les tables de marche elles-memes : {np.degrees(ref):.2f} deg)")
print("reinitialisations (touche R) aux pas :", resets[1:])
print("modes affiches :", sorted({t[0][3].split(chr(10))[0] for t in textes}))
print("BILAN :", "OK, aucun saut de consigne" if saut.max() <= ref + 1e-9 else "SAUT DETECTE")
