"""
MODELE PROVISOIRE du robot araignee (Gr2) -- famille « legacy ».

  !!! Ne PAS utiliser pour simuler. !!!
  Ces valeurs decrivent le robot PROVISOIRE (boite 200 x 200 mm, pattes L1/L2/L3 imaginees avant la livraison
  du modele SolidWorks). Elles servent SEULEMENT :
    - aux figures des anciens rapports (analysis/figures_static.py) ;
    - a l'ancien test de reception d'un URDF (legacy/verify_urdf.py).
  La simulation du vrai robot lit la geometrie, les masses et les butees dans spider/SPIDER.xml,
  et ses reglages dans robot/robot_config.py.

Toutes les valeurs [H] sont des hypotheses de l'epoque ; [D] = cahier des charges ou decision d'equipe.
Reperes : x vers l'avant, y vers la gauche, z vers le haut (repere du corps).
Numerotation (convention A, horaire vue de dessus) : 1 = AvG, 2 = AvD, 3 = ArD, 4 = ArG.
"""
import numpy as np

DEG = np.pi / 180.0

# --- Corps ---------------------------------------------------------------
TORSO_SIZE = (0.200, 0.200, 0.050)   # [H] boite 200 x 200 x 50 mm
TORSO_MASS = 2.40                    # [H] chassis + batterie (0,54 kg [D]) + electronique + 4 servos C1
ARM_MASS = 0.40                      # [D] masse du bras (decision d'equipe)
ARM_POS = (0.090, 0.0, 0.045)        # [H] bras replie a l'avant, au-dessus du chassis

# --- Patte (architecture 2 : coxa horizontale interne, femur vers le haut, tibia vers le bas)
L1 = 0.040   # [H] coxa (axe C1 -> axe C2), a l'interieur du chassis [D: position]
L2 = 0.080   # [H] femur
L3 = 0.130   # [H] tibia
FOOT_RADIUS = 0.012  # [H] pied spherique (caoutchouc)

COXA_MASS = 0.070    # [H] equerre + servo C2
FEMUR_MASS = 0.080   # [H] tube alu + servo C3
TIBIA_MASS = 0.030   # [H] tube alu + pied

# Position des axes C1 dans le repere du corps et orientation xi de chaque patte
C1_XY = 0.070        # [H] axes C1 a (+-70, +-70) mm du centre
XI_REST = 45.0 * DEG # [D] xi = 45 deg au repos (decision d'equipe)

LEG_NAMES = ["AvG", "AvD", "ArD", "ArG"]
# convention A (horaire) : (signe x, signe y)
LEG_SIGNS = {"A": [(+1, +1), (+1, -1), (-1, -1), (-1, +1)],
             # convention B : 1=AvG, 2=AvD, 3=ArG, 4=ArD (1 et 3 du meme cote)
             "B": [(+1, +1), (+1, -1), (-1, +1), (-1, -1)]}


def leg_layout(convention="A"):
    """Retourne, pour chaque patte, la position de l'axe C1 et l'angle de lacet de la patte."""
    out = []
    for sx, sy in LEG_SIGNS[convention]:
        c1 = np.array([sx * C1_XY, sy * C1_XY, 0.0])
        yaw = np.arctan2(sy, sx)  # +-45 deg ou +-135 deg
        out.append((c1, yaw))
    return out


# --- Posture de repos (angles de l'equipe : alpha, beta depuis l'horizontale, sens trigo)
ALPHA_REST = 30.0 * DEG    # [H] femur leve de 30 deg
BETA_REST = -70.0 * DEG    # [H] tibia incline de 70 deg vers le bas


def rest_foot_planar():
    """(r, z) du centre du pied par rapport a l'axe C2, en posture de repos."""
    r = L2 * np.cos(ALPHA_REST) + L3 * np.cos(BETA_REST)
    z = L2 * np.sin(ALPHA_REST) + L3 * np.sin(BETA_REST)
    return r, z


R_REST, Z_REST = rest_foot_planar()           # r ~ 0,114 m ; z ~ -0,082 m
BODY_HEIGHT_REST = -Z_REST + FOOT_RADIUS        # hauteur du centre du corps (~0,094 m)

# --- Servos du modele provisoire (remplaces pour le vrai robot par les valeurs de robot/robot_config.py)
TAU_MAX = 2.35            # [D] couple du servo dont disposait l'equipe (N.m)
OMEGA_MAX = 7.0           # [H] vitesse a vide ~ 0,15 s / 60 deg
KP = 15.0                 # [H] raideur equivalente (N.m/rad) : saturation a ~9 deg d'erreur
KV = TAU_MAX / OMEGA_MAX  # [H] amortissement equivalent force contre-electromotrice (~0,34)
ARMATURE = 0.005          # [H] inertie du rotor ramenee a la sortie (kg.m2)
JOINT_DAMPING = 0.02      # [H] frottement visqueux du reducteur

JOINT_RANGES = {          # [H] butees logicielles (rad)
    "c1": (-60 * DEG, 60 * DEG),
    "c2": (-40 * DEG, 90 * DEG),
    "c3": (-165 * DEG, 0 * DEG),
}
