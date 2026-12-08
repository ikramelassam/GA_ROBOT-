"""
Configuration du VRAI robot araignee (Gr2) -- famille « robot ».

Seules les valeurs utiles a la simulation du vrai robot sont ici, chacune une seule fois.
La geometrie, les masses et les butees ne sont PAS recopiees : elles sont lues dans spider/SPIDER.xml.
Les anciennes valeurs du modele provisoire sont isolees dans legacy/robot_provisoire.py (ne pas simuler avec).

Origine de chaque valeur :
    [XML] lue ou recopiee du XML de l'equipe (spider/SPIDER.xml)
    [D]   decision d'equipe ou cahier des charges (CdC)
    [H]   hypothese a confirmer par l'equipe

Reperes : x vers l'avant, y vers la gauche, z vers le haut (repere du corps).
"""
from pathlib import Path
import numpy as np

DEG = np.pi / 180.0       # conversion degres -> radians

# --- Chemins (definis UNE seule fois, valables quel que soit le dossier du script) ---------------------
ROOT = Path(__file__).resolve().parent.parent   # racine du projet : le dossier qui contient spider/, results/, ...
RESULTS = ROOT / "results"                      # resultats bruts (.pkl, .json)
FIGS = ROOT / "figs"                            # figures (.pdf)
FILMS = ROOT / "films"                          # films (.gif)

# --- Modele 3D -----------------------------------------------------------------------------------------
MODEL_PATH = str(ROOT / "spider" / "SPIDER.xml")   # [XML] le XML porte les butees, les ref et les masses ; l'URDF a des limites fausses (0..3)

# --- Numerotation des pattes ---------------------------------------------------------------------------
# Code (convention A, horaire vue de dessus) : 1 = AvG, 2 = AvD, 3 = ArD, 4 = ArG  => 1-3 et 2-4 en diagonale.
# Vrai modele (XML)                          : 1 = AvD (FR), 2 = AvG (FL), 3 = ArG (RL), 4 = ArD (RR)
LEG_NAMES = ["AvG", "AvD", "ArD", "ArG"]          # noms des pattes 1..4 du code
CODE_TO_REAL = {1: 2, 2: 1, 3: 4, 4: 3}           # numero du code -> numero de patte du XML
SITE_OF_REAL = {1: "FR", 2: "FL", 3: "RL", 4: "RR"}   # numero du XML -> site du centre du pied

# --- Servos et articulations ---------------------------------------------------------------------------
# Les actionneurs du XML sont remplaces par les notres dans simulation/sim.py ; ces valeurs sont celles du XML.
TAU_MAX = 1.88            # [XML] couple max des actionneurs (N.m)
KP = 20.0                 # [XML] raideur de position (N.m/rad)
KV = 0.5                  # [XML] amortissement de l'actionneur
ARMATURE = 0.003          # [XML] inertie du rotor ramenee a la sortie (kg.m2)
JOINT_DAMPING = 0.02      # [XML] frottement visqueux par articulation
JOINT_FRICTIONLOSS = 0.1  # [XML] frottement sec par articulation (N.m) -- reel a confirmer
OMEGA_MAX = 7.0           # [H] vitesse a vide du servo (rad/s) : PAS dans le XML, a confirmer
CTRL_HZ = 50.0            # [D] PWM servo analogique : une consigne toutes les 20 ms

# --- Pieds et posture ----------------------------------------------------------------------------------
FOOT_RADIUS = 0.0102      # [XML] hauteur du site pied au-dessus du sol quand le pied est a plat (mesuree dans le XML)
REST_Q = (0.0, 0.50, 1.40)   # [D] posture de repos (coxa, femur, tibia) en qpos : minimise le couple (~1,0 N.m a 3 appuis), butees en marge

# --- Environnement et charge ---------------------------------------------------------------------------
FLOOR_FRICTION = 0.8      # [H] caoutchouc sur sol de salle (a mesurer : plan incline)
PAYLOAD_MASS = 0.10       # [D] charge utile du CdC (100 g)
