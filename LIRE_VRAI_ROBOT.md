# Version du code pour le VRAI robot (SPIDER.xml de l'equipe)

Ce dossier = le code du tome 3 adapte au modele reel. Les resultats du tome 3 (80 %, 42,6 mm/s...) concernent le robot
PROVISOIRE : ils ne sont pas valables ici. Il faut relancer l'optimisation.

## Ce qui a change
| Fichier | Changement |
|---|---|
| `spider/` | SPIDER.xml, urdf/, meshes/ de l'equipe (non modifies) |
| `robot_real.py` (nouveau) | cinematique directe/inverse lue dans le modele (les reperes SolidWorks sont inclines, un IK a la main est impossible) |
| `sim.py` | charge le XML ; garde sol, freejoint, contacts ; actionneurs recrees ; pied = site FR/FL/RL/RR ; contact pied lu dans MuJoCo |
| `robot_config.py` (fin du fichier) | valeurs du XML : kp 20, kv 0,5, couple max 1,88, armature 0,003, frottement sec 0,1 ; `REST_Q` |
| `gait_v3.py` | souplesse c_z calculee par la jacobienne numerique |
| `fitness_v3.py` | formes de collision par patte |
| scripts | `spider/SPIDER.xml` a la place de l'URDF provisoire ; kp = valeur du XML |
| `verifier_modele.py` (nouveau) | verifie le modele avant toute campagne |

## Points importants
* **XML plutot qu'URDF** : l'URDF a des limites 0..3 rad et effort 0 (valeurs par defaut), le XML a les vraies butees.
* **Numerotation** : code 1 AvG, 2 AvD, 3 ArD, 4 ArG ; XML 1 = AvD (FR), 2 = AvG (FL), 3 = ArG (RL), 4 = ArD (RR) ; table `CODE_TO_REAL`.
* **Posture de repos** : la posture `home` du XML a le femur sur sa butee basse (0). `REST_Q = (0, 0.5, 1.4)` laisse de la marge et minimise le couple.
* **Couple** : 4,5 kg sur 3 pattes = ~1,0 N.m par moteur au repos, deja la moitie de 1,88. Le couple limite la foulee et la levee.
* **Pied** : plat (maillage), pas une bille. Le glissement est donc mesure sans terme de roulement ; `FOOT_RADIUS` = 10,2 mm = hauteur du site pied sur le sol.
* **A confirmer par l'equipe** : OMEGA_MAX (vitesse du servo), coefficient de frottement du sol, frottement sec reel (0,1 N.m dans le XML).
